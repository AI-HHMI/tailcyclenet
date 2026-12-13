# tailcyclenet documentation

New here? Start with the [README](../README.md): it takes you from install to
your first predictions in a few commands. These pages help once you are past
that, or when something goes wrong.

## What do you want to do?

| I want to... | Read |
|---|---|
| get my first predictions | [the README](../README.md) |
| look up a command, an option or its default | [command reference](cli.md) |
| train a model, or change how it trains | [training your models](training.md) |
| get my labels into the right layout | [preparing your data](data.md) |
| know exactly what every file and column means | [annotation format](annotation_format.md) |
| get the numbers out of a prediction folder | [what inference writes](outputs.md) |
| track several animals and keep their identities | [several animals](cli.md#several-animals) |
| fix an error, or run without a GPU or internet | [troubleshooting](troubleshooting.md) |

## Quick answers to common questions

- Can I run without a GPU? [Yes](troubleshooting.md#can-i-run-without-a-gpu).
- How do I use several GPUs? [Choosing GPUs](troubleshooting.md#how-do-i-choose-gpus-or-use-several).
- My machine has no internet. [Work offline](troubleshooting.md#my-machine-has-no-internet).
- Training stopped. [Continue it](troubleshooting.md#training-stopped-how-do-i-continue).
- Which animal is which? [Animal ids](outputs.md#which-animal-is-which).

## Help from the command line itself

Every command prints its options and their defaults, so the answer is often
one command away:

```bash
tailcyclenet --help
tailcyclenet infer --help
```
