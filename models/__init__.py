# Import prediction functions with error handling
try:
    from .faceshape import predict_faceshape
except ImportError:
    predict_faceshape = None

try:
    from .lipshape import predict_lipshape
except ImportError:
    predict_lipshape = None

try:
    from .noseshape import predict_noseshape
except ImportError:
    predict_noseshape = None

try:
    from .foreheadshape import predict_foreheadshape
except ImportError:
    predict_foreheadshape = None

try:
    from .eyesshape import (
        predict_eyesshape,
        get_service_health
    )
except ImportError:
    predict_eyesshape = None
    get_service_health = None

__all__ = [
    "predict_faceshape",
    "predict_lipshape",
    "predict_noseshape",
    "predict_foreheadshape",
    "predict_eyesshape",
    "get_service_health"
]