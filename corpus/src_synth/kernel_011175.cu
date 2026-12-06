// task: Replace specific value in int32 column with another value.
// injection_type: safe

// args:   values (input int array), toReplace (int), replacement (int), numElements (int)
// bounds: numElements > 0, values is not null
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(int* values, int toReplace, int replacement, int numElements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(numElements)) return;

    if (values[index] == toReplace) {
        values[index] = replacement;
    }

    __syncthreads();
}
