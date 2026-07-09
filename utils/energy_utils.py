import math

from predictive_coding.pc_layer import PCLayer


def collect_pc_energy(model, config, output_loss):
    """Combine internal PC energy with output CE on a stable reporting scale."""
    internal_energies = []

    for name, module in model.named_modules():
        if name == "output.pc_layer":
            continue
        if not isinstance(module, PCLayer) or not hasattr(module, "get_energy"):
            continue

        energy = module.get_energy()
        if energy is None or (isinstance(energy, float) and math.isnan(energy)):
            continue
        internal_energies.append(float(energy))

    avg_internal_energy = (
        sum(internal_energies) / len(internal_energies)
        if internal_energies
        else 0.0
    )

    return (
        config.combined_internal_weight * avg_internal_energy
        + config.combined_output_weight * float(output_loss)
    )
