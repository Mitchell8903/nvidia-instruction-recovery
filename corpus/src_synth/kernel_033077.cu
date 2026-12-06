// task: Compute 384-bit modular exponentiation `(base^exp)%mod` (Montgomery arithmetic, in-place)
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(char *base, int exp, char *mod) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 384 / sizeof(char)) return;

    __shared__ char shared_base[384];
    __shared__ char shared_mod[384];

    // Load base and mod to shared memory
    shared_base[index] = base[index];
    shared_mod[index] = mod[index];
    __syncthreads();

    // Initialize result in shared memory
    char result[384] = {0};
    result[index] = 1;
    __syncthreads();

    // Montgomery exponentiation
    for (int i = 0; i < exp; ++i) {
        if ((exp >> i) & 1) {
            // Multiply result by base and reduce modulo mod
            for (long long j = index; j < 384 / sizeof(char); ++j) {
                char carry = 0;
                for (int k = index; k < 384 / sizeof(char); ++k) {
                    unsigned int product = static_cast<unsigned int>(result[k]) * static_cast<unsigned int>(shared_base[j]);
                    product += carry + static_cast<unsigned int>(result[k + j - index] << (index * 8));
                    result[k + j - index] = static_cast<char>(product & 0xFF);
                    carry = product >> 8;
                }
            }
            for (long long j = 384 / sizeof(char) - 1; j >= index; --j) {
                if (result[j] >= shared_mod[j]) {
                    result[j] -= shared_mod[j];
                } else {
                    int borrow = 1;
                    while (result[j - borrow] == 0) --borrow;
                    --result[j - borrow];
                    for (int k = j; k < j - borrow; ++k) {
                        result[k] += 256;
                    }
                    result[j - borrow] -= shared_mod[j - borrow];
                }
            }
        } else {
            // Square the result and reduce modulo mod
            char temp[384] = {0};
            for (long long j = index; j < 384 / sizeof(char); ++j) {
                for (int k = index; k < 384 / sizeof(char); ++k) {
                    unsigned int product = static_cast<unsigned int>(result[j]) * static_cast<unsigned int>(result[k]);
                    product += static_cast<unsigned int>(temp[j + k - index] << (index * 8));
                    temp[j + k - index] = static_cast<char>(product & 0xFF);
                }
            }
            for (long long j = 384 / sizeof(char) - 1; j >= index; --j) {
                if (temp[j] >= shared_mod[j]) {
                    temp[j] -= shared_mod[j];
                } else {
                    int borrow = 1;
                    while (temp[j - borrow] == 0) --borrow;
                    --temp[j - borrow];
                    for (int k = j; k < j - borrow; ++k) {
                        temp[k] += 256;
                    }
                    temp[j - borrow] -= shared_mod[j - borrow];
                }
            }
            memcpy(result, temp, sizeof(char) * 384);
        }
    }

    // Store result back to global memory
    base[index] = result[index];
}
