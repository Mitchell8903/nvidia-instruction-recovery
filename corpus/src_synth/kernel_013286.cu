// task: Find min/max of a 3D scalar field (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input 3D float array, dimX: width of the grid, dimY: height of the grid, dimZ: depth of the grid
// bounds: 0 <= x < dimX, 0 <= y < dimY, 0 <= z < dimZ
// launch: block size should be (16, 16, 1) or smaller

extern "C" __global__ void kernel_entry(float* data, int dimX, int dimY, int dimZ, float* minOut, float* maxOut) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z;

    long long globalIdx = (long long)idz * dimY * dimX + idy * dimX + idx;

    float localMin = __float_as_int(0x7f800000); // Positive infinity
    float localMax = -__float_as_int(0x7f800000); // Negative infinity

    if (globalIdx < dimX * dimY * dimZ) {
        float value = data[globalIdx];
        if (value < localMin) localMin = value;
        if (value > localMax) localMax = value;
    }

    __shared__ float s_min[16][16];
    __shared__ float s_max[16][16];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    s_min[ty][tx] = localMin;
    s_max[ty][tx] = localMax;

    __syncthreads();

    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (ty < s && idy + s < dimY) {
            float tmpMin = s_min[ty + s][tx];
            float tmpMax = s_max[ty + s][tx];
            if (tmpMin < localMin) localMin = tmpMin;
            if (tmpMax > localMax) localMax = tmpMax;
        }
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tx < s && idx + s < dimX) {
            float tmpMin = s_min[ty][tx + s];
            float tmpMax = s_max[ty][tx + s];
            if (tmpMin < localMin) localMin = tmpMin;
            if (tmpMax > localMax) localMax = tmpMax;
        }
        __syncthreads();
    }

    s_min[0][0] = localMin;
    s_max[0][0] = localMax;

    __syncthreads();

    if (ty == 0 && tx == 0) {
        float gridMin = s_min[0][0];
        float gridMax = s_max[0][0];

        for (int i = blockDim.y - 1; i >= 1; --i) {
            __syncthreads();
            if (ty < i) {
                float tmpMin = s_min[i][tx];
                float tmpMax = s_max[i][tx];
                if (tmpMin < gridMin) gridMin = tmpMin;
                if (tmpMax > gridMax) gridMax = tmpMax;
            }
        }

        __syncthreads();

        *minOut = gridMin;
        *maxOut = gridMax;
    }
}
