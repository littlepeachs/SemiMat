"""Lazy encoder resolution keeps optional M3GNet dependencies isolated."""


def get_encoder_class(name):
    if name == "schnet":
        from models.encoders.schnet import SchNetEncoder

        return SchNetEncoder
    if name == "dpp":
        from models.encoders.dpp import DppEncoder

        return DppEncoder
    if name == "et":
        from models.encoders.et import ETEncoder

        return ETEncoder
    if name == "matgl_m3gnet":
        try:
            from models.encoders.matgl_models import MatGLM3GNetEncoder
        except ImportError as exc:
            raise ImportError(
                "M3GNet is optional. Run scripts/install_m3gnet_cuda121.sh "
                "before selecting the m3gnet backbone."
            ) from exc
        return MatGLM3GNetEncoder
    raise ValueError(f"Unknown graph encoder: {name}")
