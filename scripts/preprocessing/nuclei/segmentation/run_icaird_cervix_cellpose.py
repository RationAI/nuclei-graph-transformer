from kube_jobs import storage, submit_job


# One job per shard; each segments every SHARDS-th slide (see `shard_count` in
# configs/preprocessing/nuclei/segmentation.yaml).
SHARDS = 3
SUBMIT = range(SHARDS)  # the shards to submit, e.g. [1]

for shard in SUBMIT:
    submit_job(
        job_name=f"nuclei-graph-icaird-cervix-nuclei-segmentation-cellpose-{shard}",
        username=...,
        image="cerit.io/rationai/base:2.0.6",
        cpu=40,
        memory="100Gi",
        gpu="A100",
        public=True,
        script=[
            "git clone https://github.com/RationAI/nuclei-graph-transformer.git workdir",
            "cd workdir",
            "uv sync --frozen",
            (
                "uv run -m preprocessing.nuclei.segmentation +data=sources/icaird_cervix "
                "+experiment=preprocessing/nuclei/segmentation/icaird_cervix_cellpose "
                f"shard_count={SHARDS} shard_index={shard}"
            ),
        ],
        storage=[storage.public.DATA, storage.public.PROJECTS],
    )
