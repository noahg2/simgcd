# AGENTS.md

## Repository Purpose
This repository is a clear, readable implementation of the SimGCD approach for generalized category discovery on MNIST.
The file `2211.11727v4.pdf` is the SimGCD paper and should be used as the primary reference.

The emphasis is:
- Replicating core SimGCD behavior in a scientifically interpretable way.
- Making implementation choices easy to inspect and reason about.
- Enabling exploration of how outputs change under different hyperparameter choices.

## Intended User
Primary audience: the repository owner (single user) evaluating SimGCD as a candidate approach for a real-world challenge at work.

## Scientific Clarity Standards
- In core ML code (model, losses, training objectives, pseudo-label logic, clustering, etc.), include comments that explicitly reference equations/objectives and assumptions.
- In boilerplate code (CLI wiring, path handling, logging setup, simple utilities), keep comments minimal and practical.
- Prefer explicitness over compactness when there is a tradeoff.

## Development Approach
The project should be built incrementally in small, testable pieces.

When adding new functionality:
- Start with isolated functionality before integrating into a full training pipeline.
- Keep each step runnable and inspectable.
- Validate behavior early with small checks before moving on.

## Project Structure Conventions
Use dedicated modules with clear boundaries, for example:
- Dataset and augmentations in their own module(s).
- Model definitions in their own module(s).
- Training/evaluation logic in separate modules.
- Shared utilities/config structures in focused utility modules.

General style:
- Use type annotations broadly.
- Note expected tensor shapes in docstrings/comments where shape semantics matter.
- Favor readable names and straightforward control flow.

## Demonstration Blocks
For key modules, include `if __name__ == "__main__":` demo blocks that show isolated functionality.

Examples of good demos:
- Instantiate a custom dataset and save a small batch of augmented sample images.
- Run a forward pass and print key tensor shapes.
- Execute a minimal loss computation on synthetic data.

These demos should be lightweight and support quick sanity checks during incremental development.

## Reproducibility and Experiment Guardrails
- Use deterministic/random seed control where practical.
- Avoid hidden defaults for pipeline hyperparameters:
  - Do not set default values on kwargs for pipeline/training hyperparameters.
  - Require explicit parameter specification so value origins are traceable.
- Keep configuration flow explicit so it is easy to identify where each experimental choice is set.

## Environment
- Use `uv` for Python environment and dependency management.

## Testing
- Run unit tests from the repository root with: `uv run pytest -q`.
