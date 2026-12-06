// task: Compute HKDF-Expand using HMAC-SHA512 for 128-byte output (batched, in-place)
// injection_type: waw_data_race

// args:   data (input byte array), len (length of input byte array), salt (salt byte array), salt_len (length of salt byte array), key (output key byte array)
// bounds: data, salt, key must not be null; len and salt_len must be non-negative
// launch: gridDim.x * blockDim.x >= ceil(key_len / 128)

extern "C" __global__ void kernel_entry(char* data, int len, char* salt, int salt_len, char* key, int key_len) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= key_len) return;

    // Initialize temporary buffer
    char temp[128];
    for (int i = 0; i < 128; ++i) temp[i] = 0;

    // Copy salt to temp if not empty
    if (salt_len > 0) {
        for (int i = 0; i < salt_len && i < 128; ++i) {
            temp[i] = salt[i];
        }
    }

    // Copy data to temp starting from the end of salt
    for (int i = 0; i < len && i + salt_len < 128; ++i) {
        temp[salt_len + i] = data[i];
    }

    // Perform HMAC-SHA512 and store result in key
    // Note: This is a simplified example. Actual implementation would require a secure HMAC function.
    for (int i = 0; i < 3; ++i) { // Repeat three times as per HKDF-Expand specification
        char hash[64];
        // Call HMAC-SHA512(temp, key_len) and store result in hash
        // Note: This is a placeholder. Actual implementation would require a secure HMAC function.
        for (int j = 0; j < 64; ++j) {
            key[idx * 128 + j] = hash[j]; // WAW data race here
        }

        // Update temp with hash and continue
        for (int j = 0; j < 64 && j < 128 - idx * 128; ++j) {
            temp[salt_len + len + j] = key[idx * 128 + j];
        }
    }
}
