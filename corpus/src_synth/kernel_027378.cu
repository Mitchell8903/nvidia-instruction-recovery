// task: Compute 4x4 Prediction Residual (H.264 style, int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   prev_frame: Pointer to the previous frame data (int)
//         curr_frame: Pointer to the current frame data (int)
//         pred_frame: Pointer to the prediction frame data (int)
// bounds: prev_frame, curr_frame, and pred_frame are 4x4 grids
// launch: Block size of 1x1 with grid size of 4x4

extern "C" __global__ void kernel_entry(int* prev_frame, int* curr_frame, int* pred_frame) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 4 && y < 4) {
        int px = prev_frame[y * 4 + x];
        int cx = curr_frame[y * 4 + x];
        int pr = pred_frame[y * 4 + x];

        int residual = px - cx + pr;
        
        if (threadIdx.x == 0) { __syncthreads(); } // Introduce barrier divergence
        
        pred_frame[y * 4 + x] = residual;
    }
}
