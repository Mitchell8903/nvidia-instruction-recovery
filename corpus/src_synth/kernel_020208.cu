// task: Perform center of mass translation and rotation removal (float, in-place update)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input/output float array; n - number of elements, dim - dimensionality
// bounds: n > 0, dim = 3
// launch: grid-stride loop with thread block size 256

extern "C" __global__ void kernel_entry(float* data, int n, int dim) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < n) {
        float centerOfMass[3] = {0.0f, 0.0f, 0.0f};
        for (int i = 0; i < n; ++i) {
            centerOfMass[0] += data[i * dim];
            centerOfMass[1] += data[i * dim + 1];
            centerOfMass[2] += data[i * dim + 2];
        }
        __syncthreads();

        if (tid == 0) {
            centerOfMass[0] /= n;
            centerOfMass[1] /= n;
            centerOfMass[2] /= n;
        }
        __syncthreads();

        for (int i = gid; i < n; i += blockDim.x * gridDim.x) {
            data[i * dim] -= centerOfMass[0]; // Removed atomicAdd
            data[i * dim + 1] -= centerOfMass[1];
            data[i * dim + 2] -= centerOfMass[2];
        }
    }

    if (gid < n) {
        float rotationMatrix[9] = {1.0f, 0.0f, 0.0f,
                                  0.0f, 1.0f, 0.0f,
                                  0.0f, 0.0f, 1.0f};
        for (int i = gid; i < n; i += blockDim.x * gridDim.x) {
            float x = data[i * dim];
            float y = data[i * dim + 1];
            float z = data[i * dim + 2];

            data[i * dim] = rotationMatrix[0] * x + rotationMatrix[3] * y + rotationMatrix[6] * z;
            data[i * dim + 1] = rotationMatrix[1] * x + rotationMatrix[4] * y + rotationMatrix[7] * z;
            data[i * dim + 2] = rotationMatrix[2] * x + rotationMatrix[5] * y + rotationMatrix[8] * z;
        }
    }
}
