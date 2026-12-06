// task: Batched gather from a multi-dimensional tensor with stride for float32
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(
    float* inputTensor, 
    float* outputTensor, 
    int* indices, 
    int stride) {

    const long long B = gridDim.x * blockDim.x;
    const long long H = blockDim.y;
    const long long W = blockDim.z;

    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idxH = tid / (blockDim.y * blockDim.z);
    const long long idxW = tid % (blockDim.y * blockDim.z);

    if (tid >= B * H * W) {
        return;
    }

    const int batchIdx = indices[idxH * W + idxW];
    if (batchIdx < 0 || batchIdx >= B) {
        return;
    }

    const long long inputOffset = batchIdx * stride + idxH * H * W + idxW;
    const long long outputOffset = tid;

    __syncthreads();

    for (int c = 0; c < stride; ++c) {
        // Injected vulnerability: replace atomicAdd with a plain write
        outputTensor[outputOffset + c] = inputTensor[inputOffset + c];
        // Remove the if (threadIdx.x == 0) guard to allow multiple threads to write to the same address
    }

    __syncthreads();
}
