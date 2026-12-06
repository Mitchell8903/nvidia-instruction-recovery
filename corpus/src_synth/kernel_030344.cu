// task: FEM element transformation Jacobian calculation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x[] - input coordinates (float), y[] - output coordinates (float), num_nodes - number of nodes in the element (int)
// bounds: 0 <= i < num_nodes, 0 <= j < 3
// launch: blockDim.x >= num_nodes

__device__ float calcJacobian(float* x, float* y, int num_nodes) {
    __shared__ float shared_x[3];
    __shared__ float shared_y[3];

    int idx = threadIdx.x;

    if (idx < num_nodes) {
        shared_x[idx] = x[idx];
        shared_y[idx] = y[idx];
    }

    __syncthreads();

    float jacobian[2][2] = {0};
    for (int i = 0; i <= num_nodes; ++i) { // oob_write here
        int row = i / 3;
        int col = i % 3;
        jacobian[row][col] = shared_x[i]; // out of bounds access
    }

    __syncthreads();

    float detJ = jacobian[0][0] * jacobian[1][1] - jacobian[0][1] * jacobian[1][0];

    return detJ;
}

extern "C" __global__ void kernel_entry(float* x, float* y, float* out_jacobians, int num_elements) {
    int ele_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (ele_idx < num_elements) {
        out_jacobians[ele_idx] = calcJacobian(x + ele_idx * 3, y + ele_idx * 3, 3);
    }
}
