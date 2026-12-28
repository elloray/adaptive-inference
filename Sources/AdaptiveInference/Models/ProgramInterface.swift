import CoreAI

/// Only public boundary information. A negative extent is a wildcard on
/// that port, never a shared symbol across the model.
struct ProgramInterface: Sendable {
    typealias Ports = [String: ProgramTensor]

    struct Function: Sendable {
        let inputs, outputs, states: Ports

        init(inputs: Ports, outputs: Ports, states: Ports = [:]) {
            self.inputs = inputs
            self.outputs = outputs
            self.states = states
        }

        init?(_ fn: InferenceFunctionDescriptor) {
            func ports(
                _ names: [String], _ lookup: (String) -> InferenceValue.Descriptor?
            ) -> Ports? {
                guard names.count <= 512 else { return nil }
                var result = Ports()
                for name in names {
                    guard !name.isEmpty, name.utf8.count <= 512, result[name] == nil,
                        case .ndArray(let d) = lookup(name), d.shape.count <= 64,
                        d.shape.allSatisfy({ $0 != 0 && $0 <= Int(Int32.max) }) else { return nil }
                    result[name] = ProgramTensor(shape: d.shape, type: d.scalarType)
                }
                return result
            }
            guard let inputs = ports(fn.inputNames, fn.inputDescriptor(of:)),
                let outputs = ports(fn.outputNames, fn.outputDescriptor(of:)),
                let states = ports(fn.stateNames, fn.stateDescriptor(of:)) else { return nil }
            self.init(inputs: inputs, outputs: outputs, states: states)
        }

        func matches(_ item: ProgramSummary.Entry) -> Bool {
            inputs.count == item.inputs.count && outputs.count == item.outputs.count
                && states.count == item.states.count && Set(inputs.keys) == Set(item.inputs)
                && Set(outputs.keys) == Set(item.outputs) && Set(states.keys) == Set(item.states)
        }
    }

    let functions: [String: Function]

    init(functions: [String: Function]) { self.functions = functions }

    init?(_ descriptors: [String: InferenceFunctionDescriptor]) {
        guard descriptors.count <= 64 else { return nil }
        var result = [String: Function]()
        for (name, fn) in descriptors {
            guard !name.isEmpty, name.utf8.count <= 512, let ports = Function(fn) else { return nil }
            result[name] = ports
        }
        self.init(functions: result)
    }

    func matches(_ entries: [ProgramSummary.Entry]) -> Bool {
        entries.count == functions.count && Set(entries.map(\.name)) == Set(functions.keys)
            && entries.allSatisfy { functions[$0.name]?.matches($0) == true }
    }
}

/// Preserve indices, namespace components and key/value roles. These are
/// exporter conventions, not semantic annotations from Core AI.
enum ProgramSymbols {
    static func tokens(_ name: String) -> [String] {
        guard name.utf8.count <= 512 else { return [] }
        let letters = Array(name)
        var result = [String]()
        var word = ""
        var lower = false
        for i in letters.indices {
            let c = letters[i]
            guard c.isASCII, c.isLetter || c.isNumber else {
                if !c.isASCII { return [] }
                if !word.isEmpty { result.append(word.lowercased()) }
                word = ""
                lower = false
                continue
            }
            let acronym = i + 1 < letters.count && letters[i + 1].isLowercase
                && !(word == "I" && c == "D" && letters[i + 1] == "s")
            let numericBoundary = i > 0 && letters[i - 1].isNumber != c.isNumber
            if !word.isEmpty && (numericBoundary || c.isUppercase && (lower || acronym)) {
                result.append(word.lowercased())
                word = ""
            }
            lower = c.isLowercase
            word.append(c)
        }
        if !word.isEmpty { result.append(word.lowercased()) }
        return result
    }
}
