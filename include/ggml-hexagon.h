#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// Optional "ggml_backend_hexagon_configure_dit" procedure. Call only at a
// synchronized model/generation boundary. The selection belongs to the device.
enum ggml_hexagon_dit_route {
    GGML_HEXAGON_DIT_ERROR = -1,
    GGML_HEXAGON_DIT_HVX,
    GGML_HEXAGON_DIT_FP16,
    GGML_HEXAGON_DIT_MIXED,
    GGML_HEXAGON_DIT_INT8_ONLY,
};

struct ggml_hexagon_dit_config {
    bool prefer_int8;
    bool video;
    bool lora_active;
    bool lora_merged;
    bool model_changed;
    int  arch;      // out
    int  workers;   // out
};

typedef enum ggml_hexagon_dit_route (*ggml_backend_hexagon_configure_dit_t)(
        ggml_backend_t backend, struct ggml_hexagon_dit_config * config);

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_hexagon_init(void);

GGML_BACKEND_API bool ggml_backend_is_hexagon(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_hexagon_reg(void);

#ifdef  __cplusplus
}
#endif
