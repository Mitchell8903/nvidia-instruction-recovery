/* NVIDIA fatbinary payload decompression.
 *
 * Cubin (ELF) payloads inside a fatbinary entry are compressed with one of two
 * schemes, selected per-entry by the first bytes of the payload:
 *
 *   - zstd  : payload begins with the Zstandard magic 28 B5 2F FD (CUDA >= 13
 *             ptxas, and the sm_100/sm_120 entries in cublas). Decoded with the
 *             pure-Java aircompressor zstd decoder.
 *   - LZ77  : payload begins with a token byte (no magic). NVIDIA's custom
 *             LZ4-like scheme used by CUDA <= 12 for older arches.
 *   - raw   : payload begins with 7F 'E' 'L' 'F'; used as-is (--no-compress).
 */
package nvidiasass;

import io.airlift.compress.zstd.ZstdDecompressor;

/** Decompresses an NVIDIA fatbinary entry payload (zstd, custom LZ77, or raw). */
public final class FatbinDecompressor {

    /** Zstandard frame magic, little-endian on disk: 28 B5 2F FD. */
    private static final byte[] ZSTD_MAGIC = { 0x28, (byte) 0xB5, 0x2F, (byte) 0xFD };

    /** Minimum match length for the custom LZ77 scheme (derived: only 4 matches). */
    private static final int LZ77_MIN_MATCH = 4;

    private FatbinDecompressor() {}

    /**
     * Decompress one fatbinary entry payload.
     *
     * @param blob         the whole fatbinary blob
     * @param payloadStart byte offset of the payload within {@code blob}
     * @param compSize     payload byte length as stored (may include padding)
     * @param decompSize   decompressed size from the entry header (+56)
     * @return decompressed bytes (length {@code decompSize}), or {@code null} on failure
     */
    public static byte[] decompress(byte[] blob, int payloadStart, int compSize, long decompSize) {
        if (payloadStart < 0 || compSize < 0 || payloadStart + compSize > blob.length) {
            return null;
        }

        // Raw (uncompressed) ELF - copy through. The whole payload IS the ELF; the
        // +56 "decompressed size" field is 0 for uncompressed entries, so use
        // compSize here and check raw BEFORE the decompSize sanity gate.
        if (startsWith(blob, payloadStart, 0x7f, 'E', 'L', 'F')) {
            byte[] out = new byte[compSize];
            System.arraycopy(blob, payloadStart, out, 0, compSize);
            return out;
        }

        if (decompSize <= 0 || decompSize > (256L << 20)) {  // sanity cap 256 MiB
            return null;
        }
        int outSize = (int) decompSize;

        // zstd frame.
        if (startsWith(blob, payloadStart,
                ZSTD_MAGIC[0] & 0xff, ZSTD_MAGIC[1] & 0xff,
                ZSTD_MAGIC[2] & 0xff, ZSTD_MAGIC[3] & 0xff)) {
            return decompressZstd(blob, payloadStart, compSize, outSize);
        }

        // Otherwise: custom LZ77.
        return decompressLz77(blob, payloadStart, compSize, outSize);
    }

    // -- zstd -----------------------------------------------------------------

    private static byte[] decompressZstd(byte[] blob, int start, int compSize, int outSize) {
        // The stored payload is zero-padded after the real zstd frame; aircompressor
        // would treat the padding as a (bad) second frame, so bound the input to the
        // exact frame length determined by walking the block headers.
        int frameLen = zstdFrameLength(blob, start, compSize);
        if (frameLen <= 0) return null;
        try {
            byte[] out = new byte[outSize];
            int n = new ZstdDecompressor().decompress(blob, start, frameLen, out, 0, outSize);
            if (n != outSize) {
                byte[] trimmed = new byte[n];
                System.arraycopy(out, 0, trimmed, 0, n);
                return trimmed;
            }
            return out;
        } catch (RuntimeException e) {
            return null;
        }
    }

    /**
     * Length of the single zstd frame starting at {@code blob[start]}, by walking
     * the Zstandard frame header and block headers (RFC 8878). Returns -1 if
     * malformed.
     */
    private static int zstdFrameLength(byte[] blob, int start, int maxLen) {
        int p = start;
        int end = start + maxLen;
        if (p + 5 > end) return -1;
        p += 4;  // magic
        int fhd = blob[p++] & 0xff;
        int fcsFlag      = (fhd >> 6) & 3;
        int singleSeg    = (fhd >> 5) & 1;
        int checksumFlag = (fhd >> 2) & 1;
        int didFlag      = fhd & 3;
        if (singleSeg == 0) p += 1;                  // window descriptor
        p += new int[]{0, 1, 2, 4}[didFlag];         // dictionary id
        int fcsBytes;
        if (singleSeg == 1 && fcsFlag == 0) fcsBytes = 1;
        else fcsBytes = new int[]{0, 2, 4, 8}[fcsFlag];
        p += fcsBytes;
        // Blocks.
        while (true) {
            if (p + 3 > end) return -1;
            int bh = (blob[p] & 0xff) | ((blob[p + 1] & 0xff) << 8) | ((blob[p + 2] & 0xff) << 16);
            p += 3;
            int last  = bh & 1;
            int btype = (bh >> 1) & 3;
            int bsize = bh >> 3;
            if (btype == 3) return -1;               // reserved
            p += (btype == 1) ? 1 : bsize;           // RLE = 1 byte, else bsize bytes
            if (p > end) return -1;
            if (last == 1) break;
        }
        if (checksumFlag == 1) p += 4;
        if (p > end) return -1;
        return p - start;
    }

    // -- custom LZ77 (LZ4-like) ------------------------------------------------

    /**
     * NVIDIA fatbin LZ77 decoder. Token byte: high nibble = literal count, low
     * nibble = match length; both extend via 0xFF-terminated byte runs. A 2-byte
     * LE back-reference offset follows the literals; match length has MINMATCH=4
     * added. Driven by {@code outSize} (stops before trailing padding).
     */
    private static byte[] decompressLz77(byte[] blob, int start, int compSize, int outSize) {
        byte[] out = new byte[outSize];
        int op = 0;
        int ip = start;
        int end = start + compSize;
        try {
            while (ip < end && op < outSize) {
                int token = blob[ip++] & 0xff;
                int nlit = token >> 4;
                if (nlit == 0xf) {
                    int b;
                    do { b = blob[ip++] & 0xff; nlit += b; } while (b == 0xff);
                }
                // literals
                if (op + nlit > outSize || ip + nlit > end) return null;
                System.arraycopy(blob, ip, out, op, nlit);
                ip += nlit; op += nlit;
                if (op >= outSize) break;
                if (ip + 2 > end) return null;
                int offset = (blob[ip] & 0xff) | ((blob[ip + 1] & 0xff) << 8);
                ip += 2;
                int mlen = token & 0xf;
                if (mlen == 0xf) {
                    int b;
                    do { b = blob[ip++] & 0xff; mlen += b; } while (b == 0xff);
                }
                mlen += LZ77_MIN_MATCH;
                int matchPos = op - offset;
                if (offset <= 0 || matchPos < 0 || op + mlen > outSize) return null;
                for (int k = 0; k < mlen; k++) {
                    out[op] = out[matchPos + k];
                    op++;
                }
            }
        } catch (ArrayIndexOutOfBoundsException e) {
            return null;
        }
        if (op != outSize) return null;
        return out;
    }

    // -- helpers ---------------------------------------------------------------

    private static boolean startsWith(byte[] b, int off, int a, int c, int d, int e) {
        return off + 4 <= b.length
            && (b[off] & 0xff) == a && (b[off + 1] & 0xff) == c
            && (b[off + 2] & 0xff) == d && (b[off + 3] & 0xff) == e;
    }
}
