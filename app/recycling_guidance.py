from dataclasses import dataclass


@dataclass(frozen=True)
class RecyclingGuidance:
    display_name: str
    icon: str
    fraction: str
    container_name: str
    container_color: str
    container_hex: str
    instructions: tuple[str, ...]
    warning: str | None = None


GUIDANCE = {
    "cardboard": RecyclingGuidance(
        display_name="Cardboard",
        icon="📦",
        fraction="Paper & cardboard",
        container_name="Blue container",
        container_color="Blue",
        container_hex="#2878B5",
        instructions=(
            "Flatten cardboard boxes to reduce their volume.",
            "Place cardboard inside the appropriate container.",
            "Keep paper and cardboard reasonably clean before disposal.",
        ),
        warning=(
            "Cardboard contaminated with food, oil, paint or other "
            "substances may require a different disposal route."
        ),
    ),

    "paper": RecyclingGuidance(
        display_name="Paper",
        icon="📄",
        fraction="Paper & cardboard",
        container_name="Blue container",
        container_color="Blue",
        container_hex="#2878B5",
        instructions=(
            "Place clean paper in the blue container.",
            "Remove non-paper materials when practical.",
            "Fold large paper or cardboard items to reduce their volume.",
        ),
        warning=(
            "Paper heavily contaminated with food, oil, paint or other "
            "substances may require a different disposal route."
        ),
    ),

    "glass": RecyclingGuidance(
        display_name="Glass",
        icon="🫙",
        fraction="Glass packaging",
        container_name="Glass container",
        container_color="Green",
        container_hex="#2E8B57",
        instructions=(
            "Use the glass collection container for suitable glass packaging.",
            "Empty the item before disposal.",
            "Separate lids or caps when required by the applicable waste fraction.",
        ),
        warning=(
            "Not every glass-looking object belongs in the glass container. "
            "Mirrors, ceramics, drinking glasses and other materials may "
            "require a different disposal route."
        ),
    ),

    "plastic": RecyclingGuidance(
        display_name="Plastic",
        icon="🧴",
        fraction="Packaging",
        container_name="Packaging container",
        container_color="Yellow",
        container_hex="#D6AF20",
        instructions=(
            "Check whether the item is plastic packaging.",
            "Empty packaging before disposal.",
            "Compress containers when practical to reduce their volume.",
        ),
        warning=(
            "The classifier detects a visual plastic category, but not every "
            "plastic object belongs in the packaging container. Disposal "
            "depends on the object's actual use and composition."
        ),
    ),

    "metal": RecyclingGuidance(
        display_name="Metal",
        icon="🥫",
        fraction="Packaging",
        container_name="Packaging container",
        container_color="Yellow",
        container_hex="#D6AF20",
        instructions=(
            "Check whether the item is metal packaging.",
            "Empty cans or containers before disposal.",
            "Separate components when required by their material.",
        ),
        warning=(
            "The classifier detects a visual metal category. Metal objects "
            "that are not packaging may require another collection route "
            "or a recycling centre."
        ),
    ),

    "trash": RecyclingGuidance(
        display_name="Other waste",
        icon="🗑️",
        fraction="Other or residual waste",
        container_name="Check the appropriate disposal route",
        container_color="Neutral",
        container_hex="#555B61",
        instructions=(
            "Check whether the item belongs to a specific recyclable fraction first.",
            "Consider whether the item requires a dedicated collection point.",
            "Use official Madrid waste guidance when the material is uncertain.",
        ),
        warning=(
            "The TrashNet 'trash' class is a visual model category and does "
            "not map directly to one municipal waste fraction."
        ),
    ),
}


def get_recycling_guidance(label: str) -> RecyclingGuidance:
    """Return recycling guidance for one classifier label."""
    try:
        return GUIDANCE[label]
    except KeyError as exc:
        raise ValueError(
            f"No recycling guidance configured for class: {label}"
        ) from exc
