// task: Pack 64-bit dHash from 8x8 binary matrix using bit shifts and additions for each row
// injection_type: oob_read

extern "C" __global__ void kernel_entry(char* in, char* out) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    long long hash = 0;

    for (int col = 0; col <= 8; ++col) { // Change '<' to '<='
        hash <<= 1;
        hash |= in[row * 8 + col]; // No change needed here
    }

    out[blockIdx.y] = hash & 0xFF;
}
