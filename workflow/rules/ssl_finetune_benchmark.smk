"""Target and plotting rules of ssl_finetune_benchmark.smk."""


for task in task_names:

    rule:
        name: task
        input:
            [
                str(base_output_dir / "plots" / f"{task}_vs_datasize{suffix}{extra}.png")
                for suffix in plot_suffixes_for_task(task)
                for extra in ("", "_publication")
            ],


rule plot_finetune_benchmark:
    input:
        lambda wc: confirm_files_for_task(wc.task, method_names=plot_methods_for_suffix[wc.suffix]),
    output:
        png=str(base_output_dir / "plots" / "{task}_vs_datasize{suffix}.png"),
        png_publication=str(
            base_output_dir / "plots" / "{task}_vs_datasize{suffix}_publication.png"
        ),
        pdf=str(base_output_dir / "plots" / "{task}_vs_datasize{suffix}.pdf"),
        pdf_publication=str(
            base_output_dir / "plots" / "{task}_vs_datasize{suffix}_publication.pdf"
        ),
    wildcard_constraints:
        task="|".join(task_names),
        suffix=plot_suffix_pattern,
    resources:
        # CPU-only: overrides the profile's GPU defaults (an empty constraint selects any node).
        # The partition comes from the profile's set-resources.
        constraint="",
        gpu=0,
        runtime=20,
        mem_mb=8000,
        cpus_per_task=1,
    params:
        activate_venv_cmd=activate_venv_cmd,
        config_path=workflow_config_path,
        finetune_root=lambda wc: finetune_root,
        task=lambda wc: wc.task,
        methods=lambda wc: " ".join(plot_methods_for_suffix[wc.suffix]),
        hidden_modes=lambda wc: " ".join(plot_hidden_modes_for_suffix[wc.suffix]),
        panels=lambda wc: plot_panels_for_suffix[wc.suffix],
    shell:
        """
        {params.activate_venv_cmd}

        lijepa-plot-benchmark --config {params.config_path} --task {params.task} \
            --methods {params.methods} \
            --hidden-modes {params.hidden_modes} \
            --panels {params.panels} \
            --finetune-root {params.finetune_root} \
            --label-style both \
            --output {output.png} \
            --publication-output {output.png_publication}
        """
