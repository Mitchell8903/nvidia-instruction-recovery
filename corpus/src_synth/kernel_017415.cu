// task: Transform N vectors (not points) by N rotation matrices (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   N - number of vectors and rotations, v_in - input vectors, r_in - rotation matrices, v_out - output vectors
// bounds: N > 0, v_in[i] and v_out[i] are valid pointers for i in [0, N-1], r_in is a 3x3 matrix per vector
// launch: MinGridSize = ceil(N / blockDim.x), MaxBlockSize = 256

extern "C" __global__ void kernel_entry(int N, float* v_in, float* r_in, float* v_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const float* v = &v_in[idx * 3];
    const float* r = &r_in[idx * 9];
    float* out = &v_out[idx * 3];

    __shared__ float s_r[9];
    for (int i = 0; i < 9; ++i) {
        s_r[i] = r[i];
    }
    __syncthreads();

    float x = v[0], y = v[1], z = v[2];
    out[0] = s_r[0] * x + s_r[3] * y + s_r[6] * z;
    out[1] = s_r[1] * x + s_r[4] * y + s_r[7] * z;
    out[2] = s_r[2] * x + s_r[5] * y + s_r[8] * z;
}
