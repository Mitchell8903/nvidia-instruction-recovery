// task: Transform camera intrinsics matrix (float, scale and shift)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   M - input 3x3 transformation matrix, S - scale factor, X - x-shift, Y - y-shift
// bounds: M is a valid 3x3 float matrix, S > 0, X, Y are within the bounds of the destination image
// launch: grid stride loop with block size (1, 1, 1)

extern "C" __global__ void kernel_entry(float* M, float S, float X, float Y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    // Ensure we only write to valid memory
    if (idx < 3 && idy < 3) {
        __shared__ float shared_M[9];
        shared_M[idx + idy * 3] = M[idx + idy * 3];

        __syncthreads();

        int i = idx;
        int j = idy;

        // Transform the matrix
        if (i == 0 && j == 2) {
            M[i + j * 3] = shared_M[0] * S + X;  // Scale and shift x-axis
        } else if (i == 1 && j == 2) {
            M[i + j * 3] = shared_M[3] * S + Y;  // Scale and shift y-axis
        } else if (i == 2 && j == 0) {
            M[i + j * 3] = shared_M[6] * S;      // Scale focal length in x
        } else if (i == 2 && j == 1) {
            M[i + j * 3] = shared_M[7] * S;      // Scale focal length in y
        } else {
            M[idx + idy * 3] = shared_M[idx + idy * 3];   // Other elements remain unchanged
        }
    }
}
