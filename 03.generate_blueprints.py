import base64
import zlib
import json

import torch

def blueprint_to_json(blueprint: str):
    blueprint_bytes = blueprint[1:]
    decoded_string = base64.b64decode(blueprint_bytes)
    decompressed_string = zlib.decompress(decoded_string)
    blueprint_json = json.loads(decompressed_string)

    return blueprint_json

def json_to_blueprint(blueprint_json) -> str:
    json_bytes = json.dumps(blueprint_json, separators=(',', ':')).encode('utf-8')
    compressed_bytes = zlib.compress(json_bytes, level=9)
    b64_bytes = base64.b64encode(compressed_bytes)
    encoded_blueprint = "0" + b64_bytes.decode('utf-8')

    return encoded_blueprint

global_index = 1

def get_lamp(x: int, y: int):
    global global_index
    temp = global_index
    global_index += 1
    
    return {
        "entity_number": temp,
        "name": "small-lamp",
        'position': {'x': x, 'y': y},
        "control_behavior": {
            "use_colors": True,
            "color_mode": 2
        },
        "always_on": True
    }

def get_constant_combinator(x: int, y: int):
    global global_index
    temp = global_index
    global_index += 1
    
    return {'entity_number': temp,
    'name': 'constant-combinator',
    'position': {'x': x, 'y': y},
    'direction': 4,
    'control_behavior': {'sections': {'sections': [{'index': 1,
        'filters': [{'index': 1,
          'type': 'virtual',
          'name': 'signal-white',
          'quality': 'normal',
          'comparator': '=',
          'count': 0}]}]}}}

def get_arithmetic_combinator(x: int, y: int, signal: str, input_signal: str="white", value: int=0):
    global global_index
    temp = global_index
    global_index += 1
    
    return {'entity_number': temp,
    'name': 'arithmetic-combinator',
    'position': {'x': x, 'y': y},
    'direction': 3,
    'control_behavior': {'arithmetic_conditions': {
        "first_signal": {
            "type": "virtual",
            "name": f"signal-{input_signal}"
        },
        'second_constant': value,
      'operation': '*',
                        "output_signal": {
                            "type": "virtual",
                            "name": f"signal-{signal}"
                        }}}}

def get_decider_combinator(x: int, y: int):
    global global_index
    temp = global_index
    global_index += 1
    
    return {'entity_number': temp,
        'name': 'decider-combinator',
        'position': {'x': x, 'y': y},
        'direction': 3,
        "control_behavior": {
            "decider_conditions": {
                "conditions": [
                    {
                        "first_signal": {
                            "type": "virtual",
                            "name": "signal-each"
                        },
                        "comparator": ">"
                    }
                ],
                "outputs": [
                    {
                        "signal": {
                            "type": "virtual",
                            "name": "signal-each"
                        }
                    }
                ]
            }
        }
        }

def main():
    global global_index

    model = torch.load("./output/mlp_8x8_mnist.pth")

    # Generate the display, ROM, and input layer
    which_neuron = 0
    def get_first_neuron(x: int, y: int, signal: str):
        global global_index
        nonlocal which_neuron
        initial_index = global_index

        # Generate neuron's weights
        layer = []
        for i in range(64):
            layer.append(get_arithmetic_combinator(x + (i % 8) * 2, y + i // 8, signal, "white", int(model["fc1.weight"][which_neuron][i] * (-10000))))

        which_neuron += 1
        
        # Connect to previous layer
        wires = []
        for i in range(64):
            wires.append([initial_index - 64 + i, 1, i + initial_index, 1])
        
        # Connect weights outputs
        for i in range(8):
            for j in range(7):
                wires.append([j + initial_index + i * 8, 4, j + initial_index + 1 + i * 8, 4])

        # Connect each row through green wire
        for i in range(7):
            wires.append([initial_index + 7 + i * 8, 4, initial_index + 7 + (i + 1) * 8, 4])

        return layer, wires
    
    wires = []
    entities = []

    # Generate lamps [1-64]
    for i in range(64):
        entities.append(get_lamp(i % 8, i // 8))

    # Generate constant combinators [65-128]
    for i in range(64):
        entities.append(get_constant_combinator(i % 8, i // 8 + 8))

    # Generate neurons [129 - 192...705 - 768]
    for i in range(10):
        neuron, neuron_wires = get_first_neuron(-3, 16 + i * 8, str(i))
        entities.extend(neuron)
        wires.extend(neuron_wires)

    # Connect each neuron's output
    for i in range(9):
        wires.append([192 + i * 64, 4, 200 + i * 64, 4])

    # Generate ReLU [193]
    entities.append(get_decider_combinator(-3 + 16, 16))

    # Connect 8th combinator of first neuron to ReLU
    wires.append([136, 4, global_index - 1, 2])

    # Connect ROM with lamps
    for i in range(64):
        wires.append([i + 1, 1, i + 65, 1])

    bp = {
        'blueprint': {
            'icons': [
                {'signal': {'name': 'constant-combinator'}, 'index': 1}
            ],
            'entities': entities,
            'wires': wires,
            'item': 'blueprint',
            'version': 0
        }
    }

    with open("./output/first_blueprint.txt", "w") as f:
        f.write(json_to_blueprint(bp))

    # Generate hidden layer
    global_index = 1
    which_neuron = 0

    def get_output_neuron(x: int, y: int, signal: str):
        global global_index
        nonlocal which_neuron
        initial_index = global_index
        
        entities = []
        wires = []
        
        for i in range(10):
            entities.append(get_arithmetic_combinator(x + (i % 2) * 2, y + i // 2, signal, str(i), int(model["fc2.weight"][which_neuron][i] * (10000))))

        which_neuron += 1
        
        wires.append([initial_index, 1, initial_index + 1, 1])
        wires.append([initial_index, 3, initial_index + 1, 3])
        for i in range(4):
            # Connect inputs
            wires.append([initial_index + i * 2, 1, initial_index + (i + 1) * 2, 1])
            wires.append([initial_index + 1 + i * 2, 1, initial_index + 1 + (i + 1) * 2, 1])
        
            # Connect outputs
            wires.append([initial_index + i * 2, 3, initial_index + (i + 1) * 2, 3])
            wires.append([initial_index + 1 + i * 2, 3, initial_index + 1 + (i + 1) * 2, 3])
        
        return entities, wires

    wires = []
    entities = []

    for i in range(10):
        e, w = get_output_neuron((i % 2) * 4, i // 2 * 5, str(i))
        entities.extend(e)
        wires.extend(w)

    for i in range(5):
        wires.append([9 + i * 20, 1, 21 + i * 20, 1])
        wires.append([10 + i * 20, 1, 22 + i * 20, 1])
        wires.append([1 + i * 20, 1, 11 + i * 20, 1])

        wires.append([9 + i * 20, 3, 21 + i * 20, 3])
        wires.append([10 + i * 20, 3, 22 + i * 20, 3])
        wires.append([1 + i * 20, 3, 11 + i * 20, 3])

    bp = {
        'blueprint': {
            'icons': [
                {'signal': {'name': 'constant-combinator'}, 'index': 1}
            ],
            'entities': entities,
            'wires': wires,
            'item': 'blueprint',
            'version': 0
        }
    }

    with open("./output/second_blueprint.txt", "w") as f:
        f.write(json_to_blueprint(bp))

if __name__ == '__main__':
    main()