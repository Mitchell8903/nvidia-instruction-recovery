/* NVIDIA fatbinary container parser.
 *
 * Walks a fatbinary blob (or the concatenated fatbins in a host's .nv_fatbin) and
 * selects cubin payloads by the SM field of each entry header. Offsets were checked
 * against CUDA 13.1 output and cuobjdump -elf. The SM list is a parameter because it
 * depends on which language variants the extension carries.
 *
 * Two outer magics: CUDA <= 12.x 0x466243BA, CUDA >= 13.x 0xBA55ED50.
 */
package nvidiasass;

import ghidra.app.util.importer.MessageLog;

/** Parses an NVIDIA fatbinary blob and extracts matching cubin ELF payloads. */
public final class FatbinaryParser {

    static final int FATBIN_MAGIC_V1  = 0x466243BA;   // CUDA <= 12.x
    static final int FATBIN_MAGIC_V2  = 0xBA55ED50;   // CUDA >= 13.x
    static final int OUTER_HDR_SIZE   = 16;

    // Outer header field offsets (from fatbinary.h, stable):
    static final int OFF_HDR_SIZE     = 6;   // uint16 outer header size
    static final int OFF_FAT_SIZE     = 8;   // uint64 total blob size

    // Entry header field offsets (empirically verified, CUDA 13.1):
    static final int KIND_ELF         = 0x0002;   // cubin ELF payload
    static final int ENT_OFF_KIND     = 0;   // uint16 kind
    static final int ENT_OFF_HDR_SZ   = 4;   // uint32 entry header size
    static final int ENT_OFF_PAYLD_SZ = 8;   // uint64 payload size (bytes after header)
    static final int ENT_OFF_SM       = 28;  // uint32 SM version (0x78 = 120)
    static final int ENT_OFF_DECOMP   = 56;  // uint64 decompressed size (0 if uncompressed)

    // ELF constants (stable):
    private static final int EM_CUDA  = 190;
    private static final int ELF_OFF_EMACHINE = 18;   // uint16
    private static final int ELF_OFF_EFLAGS   = 48;   // uint32

    private FatbinaryParser() {}

    /*
     * Every entry point below takes {@code targetSms}: the SM versions we have a
     * recovered language for, in preference order (newest first). A cubin for any
     * other SM is ignored rather than disassembled with the wrong spec -- an
     * encoding recovered for one SM version says nothing about another.
     */

    /** A chosen cubin: its SM version and (decompressed) ELF bytes. */
    public static final class Selected {
        public final int sm;
        public final byte[] cubin;
        Selected(int sm, byte[] cubin) { this.sm = sm; this.cubin = cubin; }
    }

    /** Return just the best cubin's bytes (or null). */
    public static byte[] extractCubin(byte[] blob, int[] targetSms, MessageLog log) {
        Selected s = extractBest(blob, targetSms, log);
        return s == null ? null : s.cubin;
    }

    /**
     * Extract EVERY cubin whose SM equals {@code targetSm}, across all concatenated
     * fatbins in {@code blob}, decompressed and verified.
     */
    public static java.util.List<byte[]> extractAllForSm(byte[] blob, int targetSm, MessageLog log) {
        java.util.List<byte[]> out = new java.util.ArrayList<>();
        if (blob == null || blob.length < OUTER_HDR_SIZE || targetSm < 0) return out;
        int fbStart = 0, n = blob.length, fbCount = 0, guard = 0;
        while (fbStart + OUTER_HDR_SIZE <= n) {
            int magic = CubinLoader.readUInt32LE(blob, fbStart);
            if (magic != FATBIN_MAGIC_V1 && magic != FATBIN_MAGIC_V2) {
                int resync = scanForMagic(blob, fbStart, 4096);
                if (resync < 0) break;
                fbStart = resync;
                continue;
            }
            int  outerSz = readUInt16(blob, fbStart + OFF_HDR_SIZE);
            long fatSize = CubinLoader.readUInt64LE(blob, fbStart + OFF_FAT_SIZE);
            if (outerSz < OUTER_HDR_SIZE || outerSz > 256 || fatSize <= 0) break;
            long entriesEnd = Math.min((long) fbStart + outerSz + fatSize, n);
            int pos = fbStart + outerSz, ent = 0;
            while (pos + 16 <= entriesEnd) {
                int  kind   = readUInt16(blob, pos + ENT_OFF_KIND);
                int  eHdrSz = CubinLoader.readUInt32LE(blob, pos + ENT_OFF_HDR_SZ);
                long payld  = CubinLoader.readUInt64LE(blob, pos + ENT_OFF_PAYLD_SZ);
                if (eHdrSz <= 0 || eHdrSz > 4096 || payld < 0) break;
                long payloadStart = (long) pos + eHdrSz, next = payloadStart + payld;
                if (next <= pos || next > n) break;
                if (kind == KIND_ELF && payld >= 8 && eHdrSz >= 32
                        && CubinLoader.readUInt32LE(blob, pos + ENT_OFF_SM) == targetSm) {
                    long decompSz = (eHdrSz >= ENT_OFF_DECOMP + 8)
                        ? CubinLoader.readUInt64LE(blob, pos + ENT_OFF_DECOMP) : 0;
                    byte[] cubin = FatbinDecompressor.decompress(
                        blob, (int) payloadStart, (int) payld, decompSz);
                    // The +28 header field already fixed the SM; here we only confirm
                    // the decompressed bytes form a valid CUDA ELF. (Do NOT re-check
                    // the SM via e_flags: its encoding differs by GPU generation.)
                    if (cubin != null && smFromElfBytes(cubin, 0, cubin.length) >= 0) {
                        out.add(cubin);
                    }
                }
                pos = (int) next;
                if (++ent > 8192) break;
            }
            fbCount++;
            long nextFb = (long) fbStart + outerSz + fatSize;
            if (nextFb <= fbStart || nextFb >= n) break;
            fbStart = (int) nextFb;
            if (++guard > 200000) break;
        }
        log.appendMsg("FatbinaryParser",
            "Extracted " + out.size() + " sm_" + targetSm + " cubin(s) from " + fbCount + " fatbin(s).");
        return out;
    }

    /**
     * Walk EVERY concatenated fatbinary in {@code blob}, tally target cubins by SM
     * (cheaply, from the entry-header +28 field, no decompression), then decompress
     * and return the highest-priority one.
     */
    public static Selected extractBest(byte[] blob, int[] targetSms, MessageLog log) {
        if (blob == null || blob.length < OUTER_HDR_SIZE) {
            log.appendMsg("FatbinaryParser",
                "Blob too short (" + (blob == null ? 0 : blob.length) + " bytes).");
            return null;
        }

        int[] smCounts      = new int[targetSms.length];
        int[]  posByPrio    = new int[targetSms.length];
        int[]  payldByPrio  = new int[targetSms.length];
        long[] decompByPrio = new long[targetSms.length];
        java.util.Arrays.fill(posByPrio, -1);

        int fbCount = 0, totalEntries = 0;
        int fbStart = 0;
        final int n = blob.length;

        while (fbStart + OUTER_HDR_SIZE <= n) {
            int magic = CubinLoader.readUInt32LE(blob, fbStart);
            if (magic != FATBIN_MAGIC_V1 && magic != FATBIN_MAGIC_V2) {
                int resync = scanForMagic(blob, fbStart, 4096);
                if (resync < 0) break;
                fbStart = resync;
                continue;
            }
            int  outerSz = readUInt16(blob, fbStart + OFF_HDR_SIZE);
            long fatSize = CubinLoader.readUInt64LE(blob, fbStart + OFF_FAT_SIZE);
            if (outerSz < OUTER_HDR_SIZE || outerSz > 256 || fatSize <= 0) break;

            long entriesEnd = Math.min((long) fbStart + outerSz + fatSize, n);
            int pos = fbStart + outerSz;
            int ent = 0;
            while (pos + 16 <= entriesEnd) {
                int  kind    = readUInt16(blob, pos + ENT_OFF_KIND);
                int  eHdrSz  = CubinLoader.readUInt32LE(blob, pos + ENT_OFF_HDR_SZ);
                long payldSz = CubinLoader.readUInt64LE(blob, pos + ENT_OFF_PAYLD_SZ);
                if (eHdrSz <= 0 || eHdrSz > 4096 || payldSz < 0) break;
                long payloadStart = (long) pos + eHdrSz;
                long next         = payloadStart + payldSz;
                if (next <= pos || next > n) break;

                if (kind == KIND_ELF && payldSz >= 8 && eHdrSz >= 32) {
                    int hdrSm = CubinLoader.readUInt32LE(blob, pos + ENT_OFF_SM);
                    int prio  = priorityOf(hdrSm, targetSms);
                    if (prio >= 0) {
                        smCounts[prio]++;
                        if (posByPrio[prio] < 0) {
                            posByPrio[prio]    = (int) payloadStart;
                            payldByPrio[prio]  = (int) payldSz;
                            decompByPrio[prio] = (eHdrSz >= ENT_OFF_DECOMP + 8)
                                ? CubinLoader.readUInt64LE(blob, pos + ENT_OFF_DECOMP) : 0;
                        }
                    }
                }
                pos = (int) next;
                if (++ent > 8192) break;
                totalEntries++;
            }

            fbCount++;
            long nextFb = (long) fbStart + outerSz + fatSize;
            if (nextFb <= fbStart || nextFb >= n) break;
            fbStart = (int) nextFb;
            if (fbCount > 200000) break;
        }

        StringBuilder inv = new StringBuilder();
        for (int i = 0; i < targetSms.length; i++) {
            if (smCounts[i] > 0) inv.append(" sm_").append(targetSms[i]).append('=').append(smCounts[i]);
        }
        log.appendMsg("FatbinaryParser",
            "Scanned " + fbCount + " fatbin(s), " + totalEntries + " entries. Target cubins:"
            + (inv.length() == 0 ? " none" : inv.toString()));

        for (int pi = 0; pi < targetSms.length; pi++) {
            if (posByPrio[pi] < 0) continue;
            byte[] cubin = FatbinDecompressor.decompress(
                blob, posByPrio[pi], payldByPrio[pi], decompByPrio[pi]);
            if (cubin != null && smFromElfBytes(cubin, 0, cubin.length) >= 0) {
                log.appendMsg("FatbinaryParser",
                    "Loading sm_" + targetSms[pi] + " cubin (" + cubin.length + " bytes).");
                return new Selected(targetSms[pi], cubin);
            }
            log.appendMsg("FatbinaryParser",
                "sm_" + targetSms[pi] + " candidate failed decompress - trying next");
        }

        log.appendMsg("FatbinaryParser", "No usable cubin found.");
        return null;
    }

    /**
     * Which of {@code targetSms} actually have a cubin in {@code blob}, read cheaply
     * from the entry-header +28 SM field across all fatbins (no decompression),
     * returned in the caller's preference order. Drives the set of load specs the
     * loader offers, so a multi-arch fatbin can be opened as any arch it carries.
     */
    public static int[] smsPresent(byte[] blob, int[] targetSms) {
        boolean[] seen = new boolean[targetSms.length];
        int nSeen = 0;
        if (blob == null || blob.length < OUTER_HDR_SIZE) return new int[0];
        int fbStart = 0;
        final int n = blob.length;
        int guard = 0;
        while (fbStart + OUTER_HDR_SIZE <= n) {
            int magic = CubinLoader.readUInt32LE(blob, fbStart);
            if (magic != FATBIN_MAGIC_V1 && magic != FATBIN_MAGIC_V2) {
                int resync = scanForMagic(blob, fbStart, 4096);
                if (resync < 0) break;
                fbStart = resync;
                continue;
            }
            int  outerSz = readUInt16(blob, fbStart + OFF_HDR_SIZE);
            long fatSize = CubinLoader.readUInt64LE(blob, fbStart + OFF_FAT_SIZE);
            if (outerSz < OUTER_HDR_SIZE || outerSz > 256 || fatSize <= 0) break;
            long entriesEnd = Math.min((long) fbStart + outerSz + fatSize, n);
            int pos = fbStart + outerSz, ent = 0;
            while (pos + 16 <= entriesEnd) {
                int  kind   = readUInt16(blob, pos + ENT_OFF_KIND);
                int  eHdrSz = CubinLoader.readUInt32LE(blob, pos + ENT_OFF_HDR_SZ);
                long payld  = CubinLoader.readUInt64LE(blob, pos + ENT_OFF_PAYLD_SZ);
                if (eHdrSz <= 0 || eHdrSz > 4096 || payld < 0) break;
                long next = (long) pos + eHdrSz + payld;
                if (next <= pos || next > n) break;
                if (kind == KIND_ELF && eHdrSz >= 32) {
                    int prio = priorityOf(CubinLoader.readUInt32LE(blob, pos + ENT_OFF_SM), targetSms);
                    if (prio >= 0 && !seen[prio]) {
                        seen[prio] = true;
                        if (++nSeen == targetSms.length) break;   // nothing left to find
                    }
                }
                pos = (int) next;
                if (++ent > 8192) break;
            }
            if (nSeen == targetSms.length) break;
            long nextFb = (long) fbStart + outerSz + fatSize;
            if (nextFb <= fbStart || nextFb >= n) break;
            fbStart = (int) nextFb;
            if (++guard > 200000) break;
        }
        int[] out = new int[nSeen];
        for (int i = 0, k = 0; i < targetSms.length; i++) {
            if (seen[i]) out[k++] = targetSms[i];
        }
        return out;
    }

    /** Scan forward from {@code from} up to {@code window} bytes for the next
     *  fatbin magic, 4-byte aligned. Returns offset or -1. */
    private static int scanForMagic(byte[] blob, int from, int window) {
        int limit = (int) Math.min((long) from + window, blob.length - 4);
        for (int off = (from & ~3); off <= limit; off += 4) {
            int m = CubinLoader.readUInt32LE(blob, off);
            if (m == FATBIN_MAGIC_V1 || m == FATBIN_MAGIC_V2) return off;
        }
        return -1;
    }

    /** Index of {@code sm} in {@code targetSms} (= priority), or -1 if not a target. */
    private static int priorityOf(int sm, int[] targetSms) {
        for (int pi = 0; pi < targetSms.length; pi++) {
            if (targetSms[pi] == sm) return pi;
        }
        return -1;
    }

    /**
     * Read the SM version from a CUDA ELF embedded in {@code blob[start..]}.
     * Returns the SM (e.g. 120) for a valid 64-bit CUDA ELF, or -1.
     * e_flags bits [15:8] hold the SM (CUDA 13.1 sm_120: e_flags=0x6007802).
     *
     * <p>Inside a fatbin the entry header's +28 field is authoritative and this is
     * used only as a valid-CUDA-ELF check. For a STANDALONE cubin there is no entry
     * header, so it is the only SM evidence available (see {@link #smOfCubinElf}).
     * Only bits [15:8] are stable: the low byte varies by generation (0x04 up to
     * sm_90, 0x02 for sm_100/sm_120), so do not compare whole e_flags values.
     */
    static int smFromElfBytes(byte[] blob, int start, int len) {
        if (start < 0 || start + 64 > blob.length || len < 64) return -1;
        if (blob[start]     != 0x7f || blob[start + 1] != 'E'
                || blob[start + 2] != 'L' || blob[start + 3] != 'F') return -1;
        int eMachine = readUInt16(blob, start + ELF_OFF_EMACHINE);
        if (eMachine != EM_CUDA) return -1;
        int eFlags = CubinLoader.readUInt32LE(blob, start + ELF_OFF_EFLAGS);
        return (eFlags >> 8) & 0xFF;
    }

    /**
     * The SM a standalone cubin ELF claims via e_flags[15:8], or -1 if the bytes are
     * not a CUDA ELF. Checked against the authoritative fatbin entry-header SM over
     * every uncompressed cubin in corpus/bin_recover/target_kernels.so (180 entries,
     * sm_75 through sm_120, CUDA 13.1): agreement was exact. It is nonetheless a HINT by
     * the loader -- it pre-selects a variant and never rules the others out, since
     * this is one toolkit's output and arch suffixes (sm_90a and friends) are not
     * represented in it.
     */
    public static int smOfCubinElf(byte[] elf) {
        return elf == null ? -1 : smFromElfBytes(elf, 0, elf.length);
    }

    private static int readUInt16(byte[] b, int off) {
        return Byte.toUnsignedInt(b[off]) | (Byte.toUnsignedInt(b[off + 1]) << 8);
    }
}
