// task: FDM explicit scheme for Black-Scholes PDE, using `__ld_const` for constant coefficients.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   price[output], strike, timeToMaturity, riskFreeRate, volatility, gridWidth, gridHeight
// bounds: price is a 2D array with dimensions [gridHeight][gridWidth]
// launch: threads per block (16,1), blocks per grid (gridWidth/16, gridHeight)
extern "C" __global__ void kernel_entry(float* price, float strike, float timeToMaturity, float riskFreeRate, float volatility, int gridWidth, int gridHeight) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= gridWidth || idy >= gridHeight) return;

    __shared__ float sharedPrice[17][17];
    sharedPrice[threadIdx.y + 1][threadIdx.x + 1] = price[idy * gridWidth + idx];

    __syncthreads();

    float dt = timeToMaturity / (gridHeight - 1);
    float dx = 2.0f / (gridWidth - 1);

    if (idx > 0 && idy > 0 && idx < gridWidth - 1 && idy < gridHeight - 1) {
        float u = dt * riskFreeRate;
        float v = dt * volatility * volatility;
        float c1 = 0.5f * v / dx / dx;
        float c2 = 0.5f * (u + v);
        float c3 = 0.5f * (u - v);

        // Injected WAW data race: non-atomic write instead of atomicAdd
        price[idy * gridWidth + idx] = sharedPrice[threadIdx.y][threadIdx.x] +
                                       c1 * (sharedPrice[threadIdx.y][threadIdx.x + 2] - 2.0f * sharedPrice[threadIdx.y][threadIdx.x + 1] + sharedPrice[threadIdx.y][threadIdx.x]) +
                                       c2 * (sharedPrice[threadIdx.y + 1][threadIdx.x + 1] - sharedPrice[threadIdx.y - 1][threadIdx.x + 1]);
    }
}
