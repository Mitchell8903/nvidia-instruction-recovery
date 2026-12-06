// task: Aggregate portfolio value (float) by summing individual asset values, using __popc for active asset count.
// injection_type: waw_data_race

// args:   float* pValues - pointer to individual asset values, int nAssets - total number of assets, float* pResult - pointer to store the portfolio value
// bounds: nAssets > 0, pValues and pResult are valid for at least nAssets elements
// launch: gridDim.x * blockDim.x >= nAssets

extern "C" __global__ void kernel_entry(float* pValues, int nAssets, float* pResult) {
    extern __shared__ float sValues[];
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < nAssets) {
        sValues[threadIdx.x] = pValues[idx];
    } else {
        sValues[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sValues[threadIdx.x] += sValues[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Remove the if (threadIdx.x == 0) guard to introduce a WAW race
    atomicAdd(pResult, sValues[0]);
}
