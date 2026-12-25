// Public @c functions generate adaptive_coreai.h. No Swift types cross the ABI.
import CoreAI
import Foundation
import Synchronization

typealias Handle = UnsafeMutableRawPointer
public typealias CString = UnsafePointer<CChar>
typealias Message = UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>

enum Failure: Error {
    case invalid(String)
    case timeout(String)
    case missing(String)
    case function(String)
}

// All returned handles are +1. Messages and strings are owned by the caller (free).
func checked(_ message: Message, _ work: () throws -> Void) -> Int32 {
    do {
        try work()
        return 0
    } catch Failure.invalid(let text) {
        message.pointee = strdup(text)
        return 1
    } catch Failure.timeout(let text) {
        message.pointee = strdup(text)
        return 2
    } catch Failure.missing(let text) {
        message.pointee = strdup(text)
        return 3
    } catch Failure.function(let text) {
        message.pointee = strdup(text)
        return 5
    } catch {
        message.pointee = strdup(String(describing: error))
        return 4
    }
}

func retain(_ value: AnyObject) -> Handle {
    Unmanaged.passRetained(value).toOpaque()
}

func borrow<T: AnyObject>(_ handle: Handle) -> T {
    Unmanaged<T>.fromOpaque(handle).takeUnretainedValue()
}

@c(adaptive_coreai_release)
public func releaseHandle(_ handle: UnsafeMutableRawPointer) {
    Unmanaged<AnyObject>.fromOpaque(handle).release()
}

// The C++ caller blocks, never a Swift task or the main actor. All pointers have
// been converted to owned Swift values before crossing the suspension point.
func waitFor<T: Sendable>(_ body: @escaping @Sendable () async throws -> T) throws -> T {
    let ready = DispatchSemaphore(value: 0)
    let result = Mutex<Result<T, Error>?>(nil)
    Task.detached {
        do {
            let value = try await body()
            result.withLock { $0 = .success(value) }
        } catch {
            result.withLock { $0 = .failure(error) }
        }
        ready.signal()
    }
    ready.wait()
    return try result.withLock { try $0!.get() }
}

final class Model: Sendable {
    let model: AIModel
    // On macOS 27.0.1 concurrent runs of the same loaded function can
    // return zeros even for independent inputs. Serialize per model only.
    let execution = NSLock()
    let functions: [String: InferenceFunction]
    let errors: [String: String]
    let descriptionJSON: String

    init(_ url: URL, device: String, graph: Graph?) async throws {
        let options: SpecializationOptions
        switch device {
        case "auto", "default": options = .default
        case "cpu": options = .cpuOnly
        case "gpu": options = .init(preferredComputeUnitKind: .gpu)
        case "ane": options = .init(preferredComputeUnitKind: .neuralEngine)
        default: throw Failure.invalid("invalid Core AI device preference: \(device)")
        }
        model = try await AIModel(contentsOf: url, options: options)
        let names = graph.map { Array($0.entries.keys) } ?? Array(model.functionNames)
        var loaded = [String: InferenceFunction]()
        var failed = [String: String]()
        var lookupOnly = true
        var description = Description()
        for name in names.sorted() {
            do {
                let loadedFunction: InferenceFunction?
                do {
                    loadedFunction = try model.loadFunction(named: name)
                } catch {
                    throw Failure.function("failed to load function \(name): \(error)")
                }
                guard let fn = loadedFunction else {
                    throw Failure.invalid("missing Core AI function \(name)")
                }
                let d = fn.descriptor
                let inputs = try Spec.tensors(d.inputNames, d.inputDescriptor)
                let states = try Spec.tensors(d.stateNames, d.stateDescriptor)
                let outputs = try Spec.tensors(d.outputNames, d.outputDescriptor)
                try graph?.check(name, d, inputs)
                loaded[name] = fn
                description.inputs[name] = inputs
                description.states[name] = states
                description.outputs[name] = outputs
            } catch {
                guard graph?.staticShapes?.isEmpty == false else { throw error }
                if case Failure.function(let message) = error {
                    failed[name] = message
                    continue
                }
                lookupOnly = false
                failed[name] = String(describing: error)
            }
        }
        guard !loaded.isEmpty else {
            let message = "no usable entries: \(failed)"
            if lookupOnly && !failed.isEmpty { throw Failure.function(message) }
            throw Failure.invalid(message)
        }
        for (name, spec) in graph?.inputs ?? [:] {
            guard description.inputs.values.contains(where: { spec.matches($0[name]) }) else {
                throw Failure.invalid("no loaded function matches input \(name)")
            }
        }
        functions = loaded
        errors = failed
        description.errors = failed
        let info = try JSONEncoder().encode(description)
        descriptionJSON = String(decoding: info, as: UTF8.self)
    }

    struct Description: Encodable {
        var inputs = [String: [String: Spec]]()
        var states = [String: [String: Spec]]()
        var outputs = [String: [String: Spec]]()
        var errors = [String: String]()
    }
}

@c(adaptive_coreai_open)
public func openModel(_ directory: UnsafePointer<CChar>, _ device: UnsafePointer<CChar>,
                      _ toolchain: UnsafePointer<CChar>?, _ timeout: Int, _ raw: Bool,
                      _ result: UnsafeMutablePointer<UnsafeMutableRawPointer?>,
                      _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> Int32 {
    checked(error) {
        let path = URL(fileURLWithPath: String(cString: directory))
        let preference = String(cString: device)
        let graph = try raw ? nil : verify(path, toolchain).graph
        let url = raw ? path : path.appendingPathComponent("model.aimodel")
        // macOS 27.0 can race when publishing a specialization. Serialize
        // open and entry resolution for the same asset, never inference.
        let marker = (raw ? path.deletingLastPathComponent() : path).appendingPathComponent(".committed")
        let useMarker = !raw || (path.lastPathComponent == "model.aimodel" &&
                                 FileManager.default.fileExists(atPath: marker.path))
        let fd = try lock(useMarker ? marker : path, timeout)
        defer { close(fd) }
        let model = try waitFor { try await Model(url, device: preference, graph: graph) }
        result.pointee = retain(model)
    }
}

@c(adaptive_coreai_describe)
public func describe(_ model: UnsafeMutableRawPointer) -> UnsafeMutablePointer<CChar>? {
    strdup((borrow(model) as Model).descriptionJSON)
}

// A logical shape is insufficient for mutable state. Specialization can
// require interleaved storage, including padding opaque to host tensors.
@c(adaptive_coreai_state)
public func makeState(_ handle: UnsafeMutableRawPointer, _ entry: UnsafePointer<CChar>,
                      _ key: UnsafePointer<CChar>, _ result: UnsafeMutablePointer<UnsafeMutableRawPointer?>,
                      _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> Int32 {
    checked(error) {
        let model: Model = borrow(handle)
        let name = String(cString: entry)
        let state = String(cString: key)
        guard let fn = model.functions[name] else { throw Failure.missing(name) }
        guard case .ndArray(let d) = fn.descriptor.stateDescriptor(of: state),
              d.shape.allSatisfy({ $0 > 0 }) else {
            throw Failure.invalid("expected a static tensor state: \(state)")
        }
        var array = NDArray(descriptor: d)
        _ = array.mutableRawView().withUnsafeMutableBytes { base, _, _ in
            memset(base, 0, d.minimumByteCount)
        }
        result.pointee = try retain(Tensor(array))
    }
}

private func bindings(_ names: UnsafePointer<UnsafePointer<CChar>?>?,
                      _ tensors: UnsafePointer<UnsafeMutableRawPointer?>?,
                      _ count: Int) throws -> [String: Tensor] {
    guard count >= 0 else { throw Failure.invalid("negative binding count") }
    var values = [String: Tensor]()
    for i in 0..<count {
        guard let name = names?[i], let handle = tensors?[i] else {
            throw Failure.invalid("missing Core AI binding")
        }
        let key = String(cString: name)
        guard values[key] == nil else { throw Failure.invalid("duplicate binding \(key)") }
        values[key] = borrow(handle)
    }
    return values
}

// Each insertion borrows an inout value until run completes. Keep a lexical
// scope per state and return its storage even when inference throws.
private func run(_ fn: InferenceFunction, _ inputs: [String: NDArray], _ states: [String: Tensor],
                 _ index: Int, _ views: consuming InferenceFunction.MutableViews)
    async throws -> InferenceFunction.Outputs {
    if index == fn.descriptor.stateNames.count {
        return try await fn.run(inputs: inputs, states: views)
    }
    let name = fn.descriptor.stateNames[index]
    guard let state = states[name], var value = state.storage.withLock({ $0.take() }) else {
        throw Failure.invalid("missing or busy state \(name)")
    }
    defer { state.storage.withLock { $0 = value } }
    views.insert(&value, for: name)
    return try await run(fn, inputs, states, index + 1, views)
}

// Only the owning caller consumes this result after the async task has joined.
private final class Outputs {
    var values: [String: Tensor]
    init(_ values: [String: Tensor]) { self.values = values }
}

@c(adaptive_coreai_run)
public func launch(_ handle: UnsafeMutableRawPointer, _ entry: UnsafePointer<CChar>,
                   _ names: UnsafePointer<UnsafePointer<CChar>?>?,
                   _ tensors: UnsafePointer<UnsafeMutableRawPointer?>?, _ count: Int,
                   _ stateNames: UnsafePointer<UnsafePointer<CChar>?>?,
                   _ states: UnsafePointer<UnsafeMutableRawPointer?>?, _ stateCount: Int,
                   _ result: UnsafeMutablePointer<UnsafeMutableRawPointer?>,
                   _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> Int32 {
    checked(error) {
        let model: Model = borrow(handle)
        let name = String(cString: entry)
        if let message = model.errors[name] { throw Failure.invalid("failed to load \(name): \(message)") }
        guard let fn = model.functions[name] else { throw Failure.missing(name) }
        let inputs = try bindings(names, tensors, count)
        let state = try bindings(stateNames, states, stateCount)
        let desc = fn.descriptor
        guard Set(inputs.keys) == Set(desc.inputNames), Set(state.keys) == Set(desc.stateNames) else {
            throw Failure.invalid("expected inputs \(desc.inputNames) and state \(desc.stateNames)")
        }
        var seen = Set(inputs.values.map(ObjectIdentifier.init))
        for (key, tensor) in state {
            guard seen.insert(ObjectIdentifier(tensor)).inserted else {
                throw Failure.invalid("aliased mutable state \(key)")
            }
            try tensor.check(key, desc.stateDescriptor(of: key))
        }
        for (key, tensor) in inputs { try tensor.check(key, desc.inputDescriptor(of: key)) }
        // Only the synchronous caller waits on this lock. The detached
        // task never needs it, and independently loaded models can overlap.
        model.execution.lock()
        defer { model.execution.unlock() }
        let arrays = try inputs.mapValues { try $0.read() }
        let values = try waitFor { () -> [String: Tensor] in
            var outputs = try await run(fn, arrays, state, 0, .init())
            var values = [String: Tensor]()
            for key in Array(outputs.names) {
                guard let value = outputs.remove(key), let array = value.ndArray else {
                    throw Failure.invalid("unsupported non-tensor output \(key)")
                }
                values[key] = try Tensor(array)
            }
            return values
        }
        result.pointee = retain(Outputs(values))
    }
}

@c(adaptive_coreai_next)
public func nextOutput(_ handle: UnsafeMutableRawPointer, _ name: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>)
    -> UnsafeMutableRawPointer? {
    let outputs: Outputs = borrow(handle)
    guard let (key, tensor) = outputs.values.popFirst() else { return nil }
    name.pointee = strdup(key)
    return retain(tensor)
}
