// task: Interpolate vector field onto new grid points (float, trilinear interpolation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_field: float* - Input vector field data, stride = (dimZ + 2) * (dimY + 2) * (dimX + 2)
//        output_field: float* - Output interpolated vector field, stride = (outDimZ + 1) * (outDimY + 1) * (outDimX + 1)
//        dimX, dimY, dimZ: int - Dimensions of the input grid
//        outDimX, outDimY, outDimZ: int - Dimensions of the output grid
// bounds: dimX, dimY, dimZ > 0; outDimX, outDimY, outDimZ > 0
// launch: (outDimZ + 1) * (outDimY + 1) * (outDimX + 1) blocks, each with a single thread

extern "C" __global__ void kernel_entry(float* input_field, float* output_field, int dimX, int dimY, int dimZ, int outDimX, int outDimY, int outDimZ) {
    const long long outIdx = blockIdx.z * (outDimY + 1) * (outDimX + 1) + blockIdx.y * (outDimX + 1) + threadIdx.x;
    if (outIdx >= (long long)(outDimZ + 1) * (outDimY + 1) * (outDimX + 1)) return;

    float x = outIdx % (outDimX + 1);
    float y = (outIdx / (outDimX + 1)) % (outDimY + 1);
    float z = outIdx / ((outDimX + 1) * (outDimY + 1));

    int ix = static_cast<int>(x);
    int iy = static_cast<int>(y);
    int iz = static_cast<int>(z);

    float dx = x - ix;
    float dy = y - iy;
    float dz = z - iz;

    long long inputIdx000 = (iz + 1) * (dimY + 2) * (dimX + 2) + (iy + 1) * (dimX + 2) + ix;
    long long inputIdx100 = inputIdx000 + dimX + 2;
    long long inputIdx010 = inputIdx000 + (dimX + 2);
    long long inputIdx110 = inputIdx100 + (dimX + 2);
    long long inputIdx001 = inputIdx000 + (dimY + 2) * (dimX + 2);
    long long inputIdx101 = inputIdx001 + dimX + 2;
    long long inputIdx011 = inputIdx001 + (dimX + 2);
    long long inputIdx111 = inputIdx101 + (dimX + 2);

    float* inputPtr = &input_field[inputIdx000];

    float v000[3], v100[3], v010[3], v110[3], v001[3], v101[3], v011[3], v111[3];
    for (int i = 0; i < 3; ++i) {
        v000[i] = inputPtr[i];
        v100[i] = inputPtr[i + 3 * (dimX + 2)];
        v010[i] = inputPtr[i + 3 * (dimY + 2)];
        v110[i] = inputPtr[i + 3 * (dimY + 2) + 3 * (dimX + 2)];
        v001[i] = inputPtr[i + 3 * (dimZ + 1) * (dimY + 2) * (dimX + 2)];
        v101[i] = inputPtr[i + 3 * (dimZ + 1) * (dimY + 2) * (dimX + 2) + 3 * (dimX + 2)];
        v011[i] = inputPtr[i + 3 * (dimZ + 1) * (dimY + 2) * (dimX + 2) + 3 * (dimY + 2)];
        v111[i] = inputPtr[i + 3 * (dimZ + 1) * (dimY + 2) * (dimX + 2) + 3 * (dimY + 2) + 3 * (dimX + 2)];
    }

    float* outputPtr = &output_field[outIdx];
    for (int i = 0; i < 3; ++i) {
        outputPtr[i] = v000[i] * (1 - dx) * (1 - dy) * (1 - dz)
                      + v100[i] * dx * (1 - dy) * (1 - dz)
                      + v010[i] * (1 - dx) * dy * (1 - dz)
                      + v110[i] * dx * dy * (1 - dz)
                      + v001[i] * (1 - dx) * (1 - dy) * dz
                      + v101[i] * dx * (1 - dy) * dz
                      + v011[i] * (1 - dx) * dy * dz
                      + v111[i] * dx * dy * dz;
    }
}
