# Contrib Folder Guidelines

`vllm-omni-neuron` is a hardware plugin that runs diffusion and omni models with
[vLLM-Omni](https://docs.vllm.ai/projects/vllm-omni/en/latest/) on AWS Trainium. Its
`contrib` folder holds community contributions: models that community members have created
and tested with vLLM-Omni on Neuron. You can run them or adapt them in your own inference
workflows.

> **Contributing a language model?** Text-generation models served with vLLM go in the
> [`vllm-neuron` contrib folder](https://github.com/vllm-project/vllm-neuron/tree/main/contrib)
> instead.

## Using a model from the `contrib` folder

> **Note:** Contrib models are community contributions and may have limited testing or
> performance optimization compared to the officially supported models under
> `vllm_omni_neuron/diffusion/models/`. They are not tested in this repository's CI.

1. Clone this repository and install the plugin (see the
   [setup guide](../docs/getting-started/setup-guide.md)).
2. Find the model in `contrib/models/` and read its `README.md`.
3. Check the model's compatibility matrix: the instance types and the Neuron SDK, plugin
   and vLLM-Omni versions it was tested with. The plugin changes often; if your versions
   differ, check out the matching release or expect to adapt the model.
4. Install the model's package: `pip install contrib/models/<model_name>`. This registers
   the model with vLLM-Omni (see the next section).
5. Download a compatible checkpoint (the model's README links them) and run inference as
   the README shows.

## How is a contrib model registered?

vLLM-Omni maps a pipeline class name (`_class_name` in the checkpoint's
`model_index.json`) to a pipeline through its diffusion model registry. The plugin
registers its officially supported pipelines itself. Contrib models are **not** registered
by the plugin, by design: this keeps them opt-in and community-owned.

vLLM-Omni builds the pipeline in spawned worker processes, which do not see registrations
made in your script. So each contrib model is a small installable package that registers
itself through a `vllm_omni.general_plugins` entry point, which vLLM-Omni runs once in
every process. Installing the package registers the model; uninstalling it removes it.

```toml
# contrib/models/mymodel/pyproject.toml
[project]
name = "vllm-omni-neuron-contrib-mymodel"
version = "0.1.0"

[project.entry-points."vllm_omni.general_plugins"]
mymodel_neuron = "mymodel_neuron:register"

[tool.setuptools]
packages = ["mymodel_neuron"]
package-dir = { mymodel_neuron = "src" }
```

```python
# contrib/models/mymodel/src/__init__.py
def register() -> None:
    from vllm_omni.diffusion.registry import register_diffusion_model

    register_diffusion_model(
        model_arch="MyModelPipeline",  # the checkpoint's _class_name
        module_name="mymodel_neuron.pipeline",
        class_name="NeuronMyModelPipeline",
        pre_process_func_name="get_mymodel_pre_process_func",
        post_process_func_name="get_mymodel_post_process_func",
    )
```

The entry point must follow these rules:

- **Register only architectures the plugin does not.** You may replace one of vLLM-Omni's
  built-in mappings with a Neuron pipeline, but not one the plugin registers. The last
  registration wins and plugins run in entry-point discovery order, so a clash silently
  decides which pipeline runs. To list the plugin's architectures:
  `grep -rn '"model_arch"' vllm_omni_neuron/diffusion/models/`.
- **Use a unique entry-point name**, for example `<model_name>_neuron`.
- **Keep it cheap.** Do not import heavy modules (torch, your pipeline module) at module
  level; `register_diffusion_model` takes module paths, not classes.
- **Make the pre- and post-process functions importable from `module_name`.** vLLM-Omni
  looks them up there, so a pipeline module that reuses the plugin's functions must import
  them.

If you set `VLLM_PLUGINS` to restrict which plugins load, include `neuron` (the plugin)
and your entry-point name.

### Stage topology

vLLM-Omni also needs a **stage topology** whose `diffusers_class_name` matches the
checkpoint's `_class_name`. Without one, vLLM-Omni **ignores the deploy YAML**: the TP /
CP / CFG sizes are silently dropped and the pipeline loads unsharded on one NeuronCore,
which usually runs out of memory. Topologies are resolved before any entry point runs, so
a contrib package cannot register one itself. Before you start:

1. Check whether a topology already matches: search `diffusers_class_name` in vLLM-Omni's
   `vllm_omni/config/pipeline_registry.py` (and the models it imports) and in the plugin's
   `vllm_omni_neuron/diffusion/pipeline_topologies.py`.
2. If none matches, open an issue. A data-only entry in `pipeline_topologies.py` is the
   one change outside your model folder the team will consider, in its own PR.

When you test, confirm that the model uses the NeuronCores your stage config's `devices`
lists.

## Contribution guidelines

For general guidelines, see [CONTRIBUTING.md](../CONTRIBUTING.md). Open the PR with the
model contribution template: append `?template=model_contribution.md` to the PR "compare"
URL.

### Folder structure

```text
/contrib
  README.md                 (this doc)
  /models
    /<model_name>
      README.md
      pyproject.toml        (package with the vllm_omni.general_plugins entry point)
      /src                  (self-contained modeling and registration code)
      /configs              (stage configs)
      /test
        /unit               (optional)
        /module             (optional — per-component accuracy tests)
        /integration
          test_model.py     (accuracy test — serves the model through vLLM-Omni)
```

### What does a contribution include?

1. **An accuracy test** at `contrib/models/<model_name>/test/integration/test_model.py`
   that serves the model through vLLM-Omni on Neuron with one of its stage configs and
   checks the output against an **independent reference**: for example a golden video or
   image from the reference implementation (diffusers on CPU or GPU) with a similarity
   threshold, or a VBench-style score. A golden recorded by the Neuron model itself only
   catches regressions; if you use one, also include module tests as the accuracy
   evidence.
2. **A `README.md`** for your model with:
   1. A usage example: installing the package and running the model through vLLM-Omni.
   2. A compatibility matrix of the instance types (Trn2, Trn3, and so on) and the Neuron
      SDK, plugin and vLLM-Omni versions the model was tested with.
   3. Links to compatible checkpoints (for example, on the Hugging Face Hub).
   4. Instructions for running the model's tests.
   5. Known limitations (unsupported resolutions, parallel layouts or instance types).
3. **(Optional) Unit tests** under `test/unit/`, in CPU mode (`VLLM_NEURON_CPU_MODE=1`) or
   on Neuron, for example that the entry point registers the expected pipelines.
4. **(Optional) Module tests** under `test/module/` that check one component at a time
   (encoder, DiT block, VAE) against its diffusers or Hugging Face reference, using the
   [three-way comparison](../docs/model-dev/accuracy-evaluation-debugging.md#three-way-comparison).

After you open a PR, the Neuron team reviews it and requests changes as needed.

### Modeling code must be self-contained

- **Keep model-specific code local.** Anything written for your model, including custom
  kernels, stage configs and encoders, lives in your model folder.
- **Build on the plugin, but know it is not a stable API.** You may import and subclass
  the plugin's pipelines, layers and utilities (`vllm_omni_neuron`, `vllm_neuron`) and use
  the public APIs of vLLM and vLLM-Omni. The plugin's classes change without notice,
  especially their private (`_`-prefixed) members, so depend on as little as you can.
  Plugin changes are not blocked by breakage in contrib models.
- **Do not import from another contrib model's folder.** If two contrib models need the
  same helper, copy it into each, or ask the Neuron team to move it into the plugin.
- **No out-of-folder changes,** except a stage topology (see
  [Stage topology](#stage-topology)), in its own PR.
- **Record the source of copied code.** If you copy third-party code, note its source,
  revision and license next to it.

### Tests

Contrib tests are not run in this repository's CI. Run them on Trainium before you open
the PR (the [setup guide](../docs/getting-started/setup-guide.md) covers preparing an
instance) and paste the results into it.

## Relevant documentation

| Docs | What's inside |
|---|---|
| [`docs/getting-started/setup-guide.md`](../docs/getting-started/setup-guide.md) | Setting up a Trainium instance and installing the plugin |
| [`docs/model-dev/onboarding-models.md`](../docs/model-dev/onboarding-models.md) | Implementing, validating and benchmarking a model on the plugin |
| [`docs/model-dev/accuracy-evaluation-debugging.md`](../docs/model-dev/accuracy-evaluation-debugging.md) | Accuracy validation levels, the three-way comparison, debugging |
| [`docs/design/`](../docs/design/) | Plugin architecture and parallelism design |
| [`docs/models/`](../docs/models/) | Officially supported models and their configurations |
