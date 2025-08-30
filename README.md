# Factorio Digit Classifier

This repository contains helper scripts used to create the neural network blueprint.

The complete blueprint string is located in [complete_blueprint.txt](complete_blueprint.txt)

Here is a video presentation:

[![Running an AI That Recognizes Digits in Factorio](https://img.youtube.com/vi/c-v8piz9KpA/0.jpg)](https://youtu.be/c-v8piz9KpA)

## Overview
The model is a simple feedforward neural network with one hidden layer of 10 neurons.

The scripts generate the input and hidden layers as separate blueprints. The remaining parts were considered straightforward enough to complete manually. To connect the layers, link the output from the input layer's decider combinator to any input of the hidden layer.

Display data is stored as an 8x8 ROM made from constant combinators. To draw, copy the color from the side and paste it over the memory.

## Run
To generate the blueprints, follow these steps:
1. Install the dependencies: `pip install -r requirements.txt`
2. Run each script in order:
    - `01.convert_mnist.py`
    - `02.train_network.py`
    - `03.generate_blueprints.py`

The scripts ran successfully with **Python 3.11.2**.

## Output
After running all scripts, an `output` directory will be created containing:
- `first_blueprint.txt` - the input layer blueprint
- `second_blueprint.txt` - the hidden layer blueprint
- `mlp_8x8_mnist.pth` - the trained model
- `t10k-images_8x8.idx3-ubyte` - the converted test dataset
- `train-images_8x8.idx3-ubyte` - the converted training dataset

## License
[MIT License](LICENSE)