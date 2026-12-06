/* CUDA cubin loader for Ghidra.
 *
 * Accepts a standalone cubin (CUDA ELF), a raw fatbinary, or a host ELF/PE that
 * embeds one. One load spec is offered per SM the file holds (newest first), and only
 * cubins of the chosen SM are loaded, each with that SM's recovered language
 * NVIDIA_SASS:LE:128:sm_XX. Fatbin payloads are decompressed (zstd / NVIDIA LZ77) and
 * handed to Ghidra's ElfLoader. Parsing lives in FatbinaryParser/FatbinDecompressor.
 */
package nvidiasass;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.List;

import ghidra.app.cmd.disassemble.DisassembleCommand;
import ghidra.app.cmd.function.CreateFunctionCmd;
import ghidra.app.util.Option;
import ghidra.app.util.bin.ByteArrayProvider;
import ghidra.app.util.bin.ByteProvider;
import ghidra.app.util.bin.format.elf.ElfConstants;
import ghidra.app.util.bin.format.elf.ElfException;
import ghidra.app.util.bin.format.elf.ElfHeader;
import ghidra.app.util.bin.format.elf.ElfSectionHeader;
import ghidra.app.util.importer.MessageLog;
import ghidra.app.util.opinion.ElfLoader;
import ghidra.app.util.opinion.Loaded;
import ghidra.app.util.opinion.LoadSpec;
import ghidra.app.util.opinion.LoaderTier;
import ghidra.framework.model.DomainObject;
import ghidra.program.model.address.Address;
import ghidra.program.model.lang.CompilerSpecID;
import ghidra.program.model.lang.LanguageCompilerSpecPair;
import ghidra.program.model.listing.Program;
import ghidra.program.model.mem.MemoryBlock;
import ghidra.util.exception.CancelledException;
import ghidra.util.task.TaskMonitor;

public class CubinLoader extends ElfLoader {

    public static final String CUBIN_NAME = "CUDA Cubin (NVIDIA SASS)";

    // -- Container-format detection constants ---------------------------------

    private static final byte[] ELF_MAGIC = { 0x7f, 'E', 'L', 'F' };
    private static final byte[] PE_MAGIC  = { 'M', 'Z' };

    /** NVIDIA fatbinary magic, CUDA <= 12.x (LE 0x466243BA, on-disk BA 43 62 46). */
    static final byte[] FATBIN_MAGIC_V1 = { (byte) 0xBA, (byte) 0x43, 0x62, 0x46 };
    /** NVIDIA fatbinary magic, CUDA >= 13.x (LE 0xBA55ED50, on-disk 50 ED 55 BA). */
    static final byte[] FATBIN_MAGIC_V2 = { 0x50, (byte) 0xED, 0x55, (byte) 0xBA };

    // Our recovered languages are looked up on demand (never in static init) so
    // class load never touches the language registry before it is ready.
    private static final String COMPILER_ID = "default";

    private static final int EM_CUDA = ElfConstants.EM_CUDA;   // 190
    private static final String NV_FATBIN_SECTION = ".nv_fatbin";

    @Override public String getName()      { return CUBIN_NAME; }
    @Override public LoaderTier getTier()  { return LoaderTier.SPECIALIZED_TARGET_LOADER; }
    @Override public int getTierPriority() { return 50; }

    /** Group the per-cubin programs from one container into their own folder. */
    @Override public boolean loadsIntoNewFolder() { return true; }

    /**
     * The container may be a PE or raw fatbin, which ElfLoader's default options
     * would reject, so its options are only used for a bare cubin ELF. Extracted
     * cubins get ElfLoader's defaults inside {@link #load}.
     */
    @Override
    public List<Option> getDefaultOptions(ByteProvider provider, LoadSpec loadSpec,
            DomainObject domainObject, boolean loadIntoProgram, boolean loadIntoNewFolder) {
        try {
            if (detectKind(provider) == ContainerKind.CUBIN_ELF) {
                return super.getDefaultOptions(provider, loadSpec, domainObject,
                    loadIntoProgram, loadIntoNewFolder);
            }
        } catch (IOException ignored) {}
        return new ArrayList<>();
    }

    enum ContainerKind { CUBIN_ELF, FATBINARY, HOST_ELF, HOST_PE, UNKNOWN }

    // -- Format detection ------------------------------------------------------

    /**
     * One load spec per SM the file holds and this build has a language for, newest
     * first. Returns concrete language pairs because ElfLoader's own lookup would
     * resolve as plain "ELF" and hide this loader.
     */
    @Override
    public Collection<LoadSpec> findSupportedLoadSpecs(ByteProvider provider) throws IOException {
        ContainerKind kind = detectKind(provider);
        if (kind == ContainerKind.UNKNOWN) {
            return Collections.emptyList();
        }
        List<LoadSpec> specs = new ArrayList<>();
        for (int sm : candidateSms(provider, kind)) {
            try {
                LanguageCompilerSpecPair pair = new LanguageCompilerSpecPair(
                    SassLanguages.languageId(sm), new CompilerSpecID(COMPILER_ID));
                specs.add(new LoadSpec(this, 0, pair, specs.isEmpty()));
            } catch (Exception e) {
                // No language registered for this SM -- skip it and try the next.
            }
        }
        if (specs.isEmpty()) {
            // Nothing resolvable (languages not registered yet, or no recovered arch
            // in the container): offer the format with no pre-selected language so the
            // user can still pick an NVIDIA_SASS variant manually.
            return List.of(new LoadSpec(this, 0, true));
        }
        return specs;
    }

    /**
     * SMs to offer, in preference order: from fatbin entry headers, or for a bare
     * cubin from e_flags (offered first, others behind it). An SM with no recovered
     * language is never mapped to a nearby one.
     */
    private int[] candidateSms(ByteProvider provider, ContainerKind kind) throws IOException {
        int[] installed = SassLanguages.installedSms();
        if (kind != ContainerKind.CUBIN_ELF) {
            byte[] blob = getFatbinBlob(provider, kind, new MessageLog(), FATBIN_READ_CAP);
            return FatbinaryParser.smsPresent(blob, installed);
        }
        int cap = (int) Math.min(provider.length(), 64);
        int hinted = FatbinaryParser.smOfCubinElf(provider.readBytes(0, cap));
        if (hinted < 0) {
            return installed;         // unreadable e_flags: let the user choose
        }
        if (!SassLanguages.isInstalled(hinted)) {
            return new int[0];        // a real arch, but not one we recovered
        }
        int[] ordered = new int[installed.length];
        ordered[0] = hinted;
        int k = 1;
        for (int sm : installed) {
            if (sm != hinted) ordered[k++] = sm;
        }
        return ordered;
    }

    /**
     * The SM the import is being performed as: the variant named by the chosen load
     * spec. -1 when the load spec names some other language entirely (a user picking
     * a non-SASS language for a cubin), in which case the caller falls back to
     * whatever the container holds.
     */
    private static int selectedSm(ImporterSettings settings) {
        LoadSpec spec = settings.loadSpec();
        if (spec == null) return -1;
        LanguageCompilerSpecPair pair = spec.getLanguageCompilerSpec();
        if (pair == null) return -1;
        return SassLanguages.smOf(pair.languageID.getIdAsString());
    }

    /** Classify the file format; UNKNOWN when no CUDA content is found. */
    ContainerKind detectKind(ByteProvider provider) throws IOException {
        long length = provider.length();
        if (length < 4) return ContainerKind.UNKNOWN;
        byte[] hdr4 = provider.readBytes(0, (int) Math.min(4, length));

        // 1. ELF: a direct cubin, or a host ELF (.so/.o) embedding a fatbinary.
        if (startsWith(hdr4, ELF_MAGIC)) {
            if (length < 20) return ContainerKind.UNKNOWN;
            byte[] em = provider.readBytes(18, 2);
            int eMachine = Byte.toUnsignedInt(em[0]) | (Byte.toUnsignedInt(em[1]) << 8);
            if (eMachine == EM_CUDA) return ContainerKind.CUBIN_ELF;
            if (elfHasFatbinSection(provider) || scanForFatbinMagic(provider)) {
                return ContainerKind.HOST_ELF;
            }
            return ContainerKind.UNKNOWN;
        }
        // 2. Raw fatbinary blob (either magic).
        if (startsWith(hdr4, FATBIN_MAGIC_V1) || startsWith(hdr4, FATBIN_MAGIC_V2)) {
            return ContainerKind.FATBINARY;
        }
        // 3. Host PE: section-name check first, then a full magic scan.
        if (hdr4[0] == PE_MAGIC[0] && hdr4[1] == PE_MAGIC[1]) {
            if (peHasFatbinSection(provider) || scanForFatbinMagic(provider)) {
                return ContainerKind.HOST_PE;
            }
        }
        return ContainerKind.UNKNOWN;
    }

    private boolean elfHasFatbinSection(ByteProvider provider) {
        try {
            ElfHeader elf = new ElfHeader(provider, msg -> {});
            elf.parse();   // section headers/names are not populated until parse()
            for (ElfSectionHeader sec : elf.getSections()) {
                if (NV_FATBIN_SECTION.equals(sec.getNameAsString())) return true;
            }
        } catch (ElfException | IOException ignored) {}
        return false;
    }

    private boolean peHasFatbinSection(ByteProvider provider) {
        try {
            long peOff = readPeSigOffset(provider);
            if (peOff < 0) return false;
            int numSec  = readUInt16LE(provider, peOff + 6);
            int optSize = readUInt16LE(provider, peOff + 20);
            long secBase = peOff + 24 + optSize;
            for (int s = 0; s < numSec; s++) {
                byte[] name8 = provider.readBytes(secBase + 40L * s, 8);
                if (nulTrim(name8).startsWith(".nv_fatb")) return true;
            }
        } catch (IOException ignored) {}
        return false;
    }

    /** Chunk-based scan of the whole file for either fatbinary magic. */
    private boolean scanForFatbinMagic(ByteProvider provider) throws IOException {
        final int CHUNK = 128 << 10;
        long len = provider.length();
        byte[] m1 = FATBIN_MAGIC_V1, m2 = FATBIN_MAGIC_V2;
        byte[] tail = new byte[3];
        int tailLen = 0;
        for (long base = 0; base < len; base += CHUNK) {
            int chunkSz = (int) Math.min(CHUNK, len - base);
            byte[] chunk = provider.readBytes(base, chunkSz);
            int bufLen = tailLen + chunkSz;
            byte[] buf = new byte[bufLen];
            System.arraycopy(tail, 0, buf, 0, tailLen);
            System.arraycopy(chunk, 0, buf, tailLen, chunkSz);
            for (int i = 0; i + 4 <= bufLen; i++) {
                if ((buf[i] == m1[0] && buf[i+1] == m1[1] && buf[i+2] == m1[2] && buf[i+3] == m1[3])
                 || (buf[i] == m2[0] && buf[i+1] == m2[1] && buf[i+2] == m2[2] && buf[i+3] == m2[3]))
                    return true;
            }
            tailLen = Math.min(3, bufLen);
            System.arraycopy(buf, bufLen - tailLen, tail, 0, tailLen);
        }
        return false;
    }

    // -- Loading ---------------------------------------------------------------

    @Override
    public void load(Program program, ImporterSettings settings)
            throws IOException, CancelledException {
        ByteProvider provider = settings.provider();
        MessageLog log = settings.log();
        ContainerKind kind = detectKind(provider);
        log.appendMsg(getName(), "Container type: " + kind);

        if (kind == ContainerKind.CUBIN_ELF) {
            byte[] bytes = provider.readBytes(0, (int) provider.length());
            asRelocatable(bytes);
            ByteProvider elfProvider = new ByteArrayProvider(settings.importName(), bytes);
            super.load(program, withProvider(settings, elfProvider, settings.importName()));
            seedKernelDisassembly(program, log);
            return;
        }

        byte[] blob = getFatbinBlob(provider, kind, log, FATBIN_READ_CAP);
        if (blob == null) {
            log.appendMsg(getName(), "No fatbinary found in container - nothing loaded.");
            return;
        }
        // Load the arch the chosen language names. Only when the load spec names no
        // SASS variant at all do we fall back to the best arch the container holds.
        int sm = selectedSm(settings);
        byte[] cubinBytes;
        if (sm >= 0) {
            List<byte[]> cubins = FatbinaryParser.extractAllForSm(blob, sm, log);
            cubinBytes = cubins.isEmpty() ? null : cubins.get(0);
        } else {
            FatbinaryParser.Selected best =
                FatbinaryParser.extractBest(blob, SassLanguages.installedSms(), log);
            cubinBytes = best == null ? null : best.cubin;
            sm = best == null ? -1 : best.sm;
        }
        if (cubinBytes == null) {
            log.appendMsg(getName(), (sm >= 0 ? "No " + SassLanguages.smName(sm) + " cubin"
                : "No cubin for any installed language variant") + " found - nothing loaded.");
            return;
        }
        log.appendMsg(getName(), "Cubin loaded: " + cubinBytes.length + " bytes ("
            + SassLanguages.smName(sm) + ").");
        asRelocatable(cubinBytes);
        ByteProvider cubinProvider = new ByteArrayProvider(settings.importName(), cubinBytes);
        super.load(program, withProvider(settings, cubinProvider, settings.importName()));
        seedKernelDisassembly(program, log);
    }

    /**
     * Split a host container / fatbin into one program per cubin OF THE SELECTED SM,
     * so every kernel group for that arch is loaded. A direct cubin ELF, or a
     * container with <= 1 matching cubin, uses the default single-program path.
     */
    @Override
    protected List<Loaded<Program>> loadProgram(ImporterSettings settings)
            throws CancelledException, IOException {
        ByteProvider provider = settings.provider();
        MessageLog log = settings.log();
        ContainerKind kind = detectKind(provider);

        int sm = selectedSm(settings);
        if (kind == ContainerKind.CUBIN_ELF || kind == ContainerKind.UNKNOWN || sm < 0) {
            return super.loadProgram(settings);   // load() handles extraction + messaging
        }
        byte[] blob = getFatbinBlob(provider, kind, log, FATBIN_READ_CAP);
        List<byte[]> cubins = (blob != null)
            ? FatbinaryParser.extractAllForSm(blob, sm, log) : Collections.emptyList();
        if (cubins.size() <= 1) {
            return super.loadProgram(settings);
        }

        List<Loaded<Program>> all = new ArrayList<>();
        boolean ok = false;
        try {
            String base = settings.importNameOnly();
            for (int i = 0; i < cubins.size(); i++) {
                settings.monitor().checkCancelled();
                byte[] cubin = cubins.get(i);
                asRelocatable(cubin);
                String name = base + ".sm" + sm + "." + i + ".cubin";
                ByteProvider cp = new ByteArrayProvider(name, cubin);
                all.addAll(super.loadProgram(withProvider(settings, cp, name)));
            }
            log.appendMsg(getName(), "Loaded " + cubins.size()
                + " " + SassLanguages.smName(sm) + " cubins as separate programs.");
            ok = true;
            return all;
        } finally {
            if (!ok) all.forEach(Loaded::close);
        }
    }

    /**
     * Disassemble every 16-byte slot of each executable block and create a function
     * at its start. Following control flow instead would stop at the first word whose
     * form was never recovered.
     */
    private void seedKernelDisassembly(Program program, MessageLog log) {
        for (MemoryBlock block : program.getMemory().getBlocks()) {
            if (!block.isExecute()) continue;
            Address start = block.getStart();
            Address end = block.getEnd();
            program.getListing().clearCodeUnits(start, end, false);
            for (Address a = start; a != null && a.compareTo(end) <= 0; ) {
                new DisassembleCommand(a, null, false).applyTo(program, TaskMonitor.DUMMY);
                try {
                    a = a.addNoWrap(16);
                } catch (ghidra.program.model.address.AddressOverflowException e) {
                    break;
                }
            }
            new CreateFunctionCmd(start).applyTo(program, TaskMonitor.DUMMY);
        }
        seedKernelParameters(program, log);
    }

    /**
     * Label each kernel's parameter slots and cross-reference their reads (see
     * CudaParamAnnotator). Done in the loader because headless analysis only runs on
     * the first program of a multi-cubin import; CudaKernelParamAnalyzer does the same
     * when re-run by hand. Both are idempotent.
     */
    private void seedKernelParameters(Program program, MessageLog log) {
        int kernels = 0;
        for (MemoryBlock block : program.getMemory().getBlocks()) {
            String kernel = CudaKernelParams.kernelOfInfoBlock(block.getName());
            if (kernel == null) continue;
            CudaKernelParams params = CudaKernelParams.forKernel(program, kernel);
            if (params == null) continue;          // kernel takes no parameters
            if (CudaParamAnnotator.apply(program, kernel,
                    CudaKernelParamAnalyzer.kernelEntry(program, kernel), params, null) != null) {
                kernels++;
            }
        }
        if (kernels > 0) {
            log.appendMsg(getName(), "Parameter layout recovered for " + kernels + " kernel(s).");
        }
    }

    /**
     * Mark a cubin ELF as ET_REL and strip its program headers so Ghidra lays each
     * allocated section in its own address range instead of stacking them at
     * sh_addr=0 (which CUDA cubins all use; the driver assigns addresses at launch).
     * Also zeroes e_phnum so no Elf64_Phdr[] data definition overlays the code at
     * address 0. Edits in place; no-op if not a 64-bit little-endian ELF.
     */
    private static void asRelocatable(byte[] elf) {
        if (elf == null || elf.length < 58) return;
        if (elf[0] != 0x7f || elf[1] != 'E' || elf[2] != 'L' || elf[3] != 'F') return;
        elf[16] = 0x01; elf[17] = 0x00;   // e_type -> ET_REL(1)
        elf[56] = 0x00; elf[57] = 0x00;   // e_phnum -> 0
    }

    /** Copy {@code settings} with a different provider and import name. */
    private static ImporterSettings withProvider(ImporterSettings s, ByteProvider provider,
            String importName) {
        return new ImporterSettings(provider, importName, s.project(), s.projectRootPath(),
            s.mirrorFsLayout(), s.loadSpec(), s.options(), s.consumer(), s.log(), s.monitor());
    }

    // -- Cubin extraction ------------------------------------------------------

    /** Cap for reading an embedded fatbin region (host .nv_fatbin can be 100s of MB;
     *  the first tens of MB already contain a cubin of any SM present). */
    private static final int FATBIN_READ_CAP = 64 << 20;   // 64 MiB

    private byte[] getFatbinBlob(ByteProvider provider, ContainerKind kind, MessageLog log,
            int maxLen) throws IOException {
        switch (kind) {
            case FATBINARY:
                return provider.readBytes(0, (int) Math.min(provider.length(), maxLen));
            case HOST_ELF: {
                byte[] fb = extractFatbinFromElfSection(provider, log, maxLen);
                return fb != null ? fb : extractFatbinByScan(provider, log, maxLen);
            }
            case HOST_PE:
                return extractFatbinFromPe(provider, log, maxLen);
            default:
                return null;
        }
    }

    private byte[] extractFatbinFromElfSection(ByteProvider provider, MessageLog log, int maxLen)
            throws IOException {
        try {
            ElfHeader elf = new ElfHeader(provider, msg -> {});
            elf.parse();   // section headers/names are not populated until parse()
            for (ElfSectionHeader sec : elf.getSections()) {
                if (!NV_FATBIN_SECTION.equals(sec.getNameAsString())) continue;
                long off  = sec.getOffset();
                long size = Math.min(sec.getSize(), maxLen);
                if (size < 4 || size > Integer.MAX_VALUE) continue;
                log.appendMsg(getName(), "Found .nv_fatbin section at ELF offset 0x"
                    + Long.toHexString(off) + " size=" + sec.getSize() + " (reading " + size + ")");
                return provider.readBytes(off, (int) size);
            }
        } catch (ElfException | IOException e) {
            log.appendMsg(getName(), "ELF parse error: " + e.getMessage());
        }
        log.appendMsg(getName(), "No .nv_fatbin section found in host ELF.");
        return null;
    }

    private byte[] extractFatbinFromPe(ByteProvider provider, MessageLog log, int maxLen)
            throws IOException {
        byte[] fromSec = extractFatbinFromPeSection(provider, log, maxLen);
        return fromSec != null ? fromSec : extractFatbinByScan(provider, log, maxLen);
    }

    private byte[] extractFatbinFromPeSection(ByteProvider provider, MessageLog log, int maxLen)
            throws IOException {
        try {
            long peOff = readPeSigOffset(provider);
            if (peOff < 0) return null;
            int numSec  = readUInt16LE(provider, peOff + 6);
            int optSize = readUInt16LE(provider, peOff + 20);
            long secBase = peOff + 24 + optSize;
            for (int s = 0; s < numSec; s++) {
                byte[] secHdr = provider.readBytes(secBase + 40L * s, 40);
                if (!nulTrim(Arrays.copyOf(secHdr, 8)).startsWith(".nv_fatb")) continue;
                long rawSz  = Integer.toUnsignedLong(readUInt32LE(secHdr, 16));
                long rawOff = Integer.toUnsignedLong(readUInt32LE(secHdr, 20));
                if (rawSz < 4) continue;
                int readLen = (int) Math.min(rawSz, maxLen);
                log.appendMsg(getName(), "Found .nv_fatbin PE section: rawOff=0x"
                    + Long.toHexString(rawOff) + " size=" + rawSz + " (reading " + readLen + ")");
                return provider.readBytes(rawOff, readLen);
            }
        } catch (IOException ignored) {}
        return null;
    }

    /**
     * Chunk-based scan for a fatbinary anywhere in the file. On the first valid
     * magic, returns the whole region from that offset (capped at {@code maxLen})
     * so ALL concatenated fatbins are handed to the parser -- not just the first
     * fatbin, whose payload-only {@code fatSize} would truncate its final entry.
     */
    private byte[] extractFatbinByScan(ByteProvider provider, MessageLog log, int maxLen)
            throws IOException {
        final int CHUNK = 128 << 10;
        long len = provider.length();
        byte[] m1 = FATBIN_MAGIC_V1, m2 = FATBIN_MAGIC_V2;
        byte[] tail = new byte[3];
        int tailLen = 0;
        for (long base = 0; base < len; base += CHUNK) {
            int chunkSz = (int) Math.min(CHUNK, len - base);
            byte[] chunk = provider.readBytes(base, chunkSz);
            int bufLen = tailLen + chunkSz;
            byte[] buf = new byte[bufLen];
            System.arraycopy(tail, 0, buf, 0, tailLen);
            System.arraycopy(chunk, 0, buf, tailLen, chunkSz);
            for (int i = 0; i + 4 <= bufLen; i++) {
                if ((buf[i] == m1[0] && buf[i+1] == m1[1] && buf[i+2] == m1[2] && buf[i+3] == m1[3])
                 || (buf[i] == m2[0] && buf[i+1] == m2[1] && buf[i+2] == m2[2] && buf[i+3] == m2[3])) {
                    long off = (base - tailLen) + i;
                    if (off < 0 || off + 16 > len) continue;
                    byte[] hdr16 = provider.readBytes(off, 16);
                    long fatSize = readUInt64LE(hdr16, 8);
                    if (fatSize < 16 || fatSize > 512L << 20 || off + 16 + fatSize > len) continue;
                    int readLen = (int) Math.min(len - off, maxLen);
                    log.appendMsg(getName(), "Found fatbinary at 0x" + Long.toHexString(off)
                        + " (first fatSize=" + fatSize + ", reading " + readLen + " to cover all fatbins)");
                    return provider.readBytes(off, readLen);
                }
            }
            tailLen = Math.min(3, bufLen);
            System.arraycopy(buf, bufLen - tailLen, tail, 0, tailLen);
        }
        log.appendMsg(getName(), "No fatbinary magic found by scan.");
        return null;
    }

    // -- PE header helpers -----------------------------------------------------

    private long readPeSigOffset(ByteProvider provider) throws IOException {
        if (provider.length() < 0x40) return -1;
        long peOff = Integer.toUnsignedLong(readUInt32LE(provider.readBytes(0x3C, 4), 0));
        if (peOff + 4 > provider.length()) return -1;
        byte[] sig = provider.readBytes(peOff, 4);
        if (sig[0] != 'P' || sig[1] != 'E' || sig[2] != 0 || sig[3] != 0) return -1;
        return peOff;
    }

    private int readUInt16LE(ByteProvider p, long off) throws IOException {
        byte[] b = p.readBytes(off, 2);
        return Byte.toUnsignedInt(b[0]) | (Byte.toUnsignedInt(b[1]) << 8);
    }

    // -- Byte-level utilities (package-visible for FatbinaryParser) ------------

    static boolean startsWith(byte[] data, byte[] prefix) {
        if (data.length < prefix.length) return false;
        for (int i = 0; i < prefix.length; i++) {
            if (data[i] != prefix[i]) return false;
        }
        return true;
    }

    static int readUInt32LE(byte[] b, int off) {
        return  Byte.toUnsignedInt(b[off])
              | (Byte.toUnsignedInt(b[off + 1]) << 8)
              | (Byte.toUnsignedInt(b[off + 2]) << 16)
              | (Byte.toUnsignedInt(b[off + 3]) << 24);
    }

    static long readUInt64LE(byte[] b, int off) {
        return Integer.toUnsignedLong(readUInt32LE(b, off))
             | ((long) Integer.toUnsignedLong(readUInt32LE(b, off + 4)) << 32);
    }

    static String nulTrim(byte[] b) {
        int end = 0;
        while (end < b.length && b[end] != 0) end++;
        return new String(b, 0, end);
    }
}
