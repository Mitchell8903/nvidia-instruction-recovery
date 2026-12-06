// task: Perform chroma intra-prediction for 8x8 blocks (interleaved Cb/Cr, fixed modes)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input buffer with interleaved Cb/Cr data, out: output buffer for predicted values
// bounds: in and out are 8x8 blocks of interleaved Cb/Cr values; valid indices are [0, 7]
// launch: grid size (1, 1), block size (8, 8)
extern "C" __global__ void kernel_entry(char* in, char* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= 8 || y >= 8) return;

    // Load input data
    const int idx = y * 16 + x; // 16 elements per row (Cb and Cr)
    char cb = in[idx];
    char cr = in[idx + 1];

    // Intra-prediction for chroma
    char pred_cb;
    char pred_cr;

    if (x == 0) {
        // Left boundary prediction
        pred_cb = in[y * 16]; // Cb from the top-left corner
        pred_cr = in[y * 16 + 1];
    } else {
        // Horizontal prediction using left samples
        pred_cb = (cb + cb - in[idx - 2]) / 2;
        pred_cr = (cr + cr - in[idx - 2]) / 2;
    }

    if (y == 0) {
        // Top boundary prediction
        pred_cb = (cb + cb - in[idx - 16]) / 2;
        pred_cr = (cr + cr - in[idx - 16]) / 2;
    } else {
        // Vertical prediction using top samples
        pred_cb = (cb + cb - in[idx - 17]); // Shifted by +1 to introduce OOB read
        pred_cr = (cr + cr - in[idx - 17]) / 2;
    }

    // Average of horizontal and vertical predictions
    pred_cb = (pred_cb + pred_cb) / 2;
    pred_cr = (pred_cr + pred_cr) / 2;

    // Store predicted values
    out[y * 8 + x] = pred_cb; // Cb value
    out[y * 8 + x + 1] = pred_cr; // Cr value
}
