// task: 2D Simpson's 1/3 Rule for double 2D Gaussian (exp(-(x^2+y^2))) on a grid with global atomic sum using __fmaf for evaluation with explicit L1 cache hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   xStart, yStart - start coordinates of the grid
//        dx, dy - step sizes in x and y directions
//        nX, nY - number of points in x and y directions
// bounds: xStart, yStart are floats, dx, dy are floats, nX, nY are ints
// launch: nX and nY must be multiples of 2 for Simpson's rule to apply

__device__ float gaussian(float x, float y) {
    return __expf(-(x * x + y * y));
}

extern "C" __global__ void kernel_entry(
    float* result,
    float xStart, float yStart,
    float dx, float dy,
    int nX, int nY
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nX || y >= nY) return;

    __shared__ float cache[5][5];
    int cacheIndex = threadIdx.x + 2; // Centered at (0, 0)

    float xVal = xStart + x * dx;
    float yVal = yStart + y * dy;

    cache[cacheIndex][cacheIndex] = gaussian(xVal, yVal);

    if (threadIdx.x < 2 || threadIdx.y < 2) return; // Wait for the rest to initialize

    __syncthreads();

    // Load surrounding points
    cache[cacheIndex - 1][cacheIndex] = gaussian(xStart + (x - 1) * dx, yVal);
    cache[cacheIndex + 1][cacheIndex] = gaussian(xStart + (x + 1) * dx, yVal);
    cache[cacheIndex][cacheIndex - 1] = gaussian(xVal, yStart + (y - 1) * dy);
    cache[cacheIndex][cacheIndex + 1] = gaussian(xVal, yStart + (y + 1) * dy);

    // Removed __syncthreads() here to introduce RAW race
    // __syncthreads();

    // Load diagonal points
    if (threadIdx.x >= 2 && threadIdx.y >= 2) {
        cache[cacheIndex - 1][cacheIndex - 1] = gaussian(xStart + (x - 1) * dx, yStart + (y - 1) * dy);
        cache[cacheIndex + 1][cacheIndex + 1] = gaussian(xStart + (x + 1) * dx, yStart + (y + 1) * dy);
    }

    __syncthreads();

    // Apply Simpson's rule
    if (threadIdx.x % 2 == 0 && threadIdx.y % 2 == 0) {
        float value = cache[cacheIndex][cacheIndex];
        value += 4.0f * (cache[cacheIndex - 1][cacheIndex] + cache[cacheIndex][cacheIndex - 1] + cache[cacheIndex + 1][cacheIndex]);
        value += 2.0f * (cache[cacheIndex - 1][cacheIndex - 1] + cache[cacheIndex - 1][cacheIndex + 1] + cache[cacheIndex + 1][cacheIndex - 1] + cache[cacheIndex + 1][cacheIndex + 1]);
        value *= dx * dy / 9.0f;

        atomicAdd(result, value);
    }
}
