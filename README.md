<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:4B6CB7,100:182848&height=180&section=header&text=Homemade%20AI&fontSize=48&fontColor=ffffff&animation=fadeIn" />

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=20&pause=1000&color=4B6CB7&center=true&vCenter=true&width=500&lines=No+frameworks.+No+autograd.+Just+numpy.;Forward+pass+%E2%86%92+loss+%E2%86%92+backprop+%E2%86%92+repeat.;Trained+from+scratch+every+Tuesday+%26+Thursday." />

[![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/numpy-only-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

## What this is

A neural network built **from scratch**, for the sake of understanding it, not for the sake of shipping it. No PyTorch, no TensorFlow, no autograd — every forward pass, loss, and gradient in this repo is hand-derived math, implemented with plain NumPy arrays. The only outside library is `scikit-learn`, and only to download the raw MNIST pixels — the model itself doesn't touch it.

If it's readable and the math checks out, it's doing its job.

## Architecture

```
input (784)  →  hidden (128, ReLU)  →  output (10, softmax)
```

A single hidden layer — the minimum needed to make backpropagation non-trivial. Bigger than one layer just means repeating the same chain-rule step one more time.

| Piece | What it does |
|---|---|
| `load_data()` | Downloads MNIST, scales pixels to `[0, 1]`, one-hot encodes labels |
| `forward()` | `x → z1 → relu → z2 → softmax`, all matrix ops |
| `cross_entropy_loss()` | How wrong the predictions are |
| `backward()` | Chain rule, applied layer by layer, all the way back to `w1` |
| `train()` | Mini-batch gradient descent over the whole dataset |

## Running it

```bash
pip install numpy scikit-learn
python AI.py
```

Trains for 10 epochs and prints loss / train accuracy / test accuracy after each one. On this architecture, expect somewhere north of 95% test accuracy — though `lr`, `hidden_size`, and `epochs` are all worth tweaking to see how they move that number.

## Why

Every layer of abstraction a framework gives you (`.backward()`, `optimizer.step()`, `nn.Linear`) is a layer of understanding you get to skip — or a layer you never had to build, depending on how you look at it. This project takes the second view.

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:182848,100:4B6CB7&height=100&section=footer" />
</div>
