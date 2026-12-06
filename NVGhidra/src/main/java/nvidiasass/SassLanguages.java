/* The recovered SASS languages, NVIDIA_SASS:LE:128:sm_XX, one variant per arch.
 *
 * Variants are discovered from Ghidra's language service at run time, so adding an
 * arch only needs its tables and a regenerated language directory. The id format
 * must match scripts/sleigh.py.
 */
package nvidiasass;

import java.util.ArrayList;
import java.util.List;

import ghidra.program.model.lang.LanguageDescription;
import ghidra.program.model.lang.LanguageID;
import ghidra.program.util.DefaultLanguageService;

public final class SassLanguages {

    /** Shared processor name; one language variant per SM version. */
    public static final String PROCESSOR = "NVIDIA_SASS";
    /** SASS instruction word width, and the language id's size field. */
    public static final int WORD_BITS = 128;

    private static final String ID_PREFIX = PROCESSOR + ":LE:" + WORD_BITS + ":sm_";

    /**
     * Used only if the language service cannot be queried (it is unavailable very
     * early in start-up). Listing an SM here that the installed extension has no
     * .sla for is harmless: building its LanguageID simply fails and the SM is
     * dropped.
     */
    private static final int[] FALLBACK_SMS = { 120, 100, 90, 86, 80, 75 };

    /** Cached only once the language service has actually answered. */
    private static volatile int[] cached;

    private SassLanguages() {}

    /** The LanguageID of an SM's variant, e.g. 120 -> NVIDIA_SASS:LE:128:sm_120. */
    public static LanguageID languageId(int sm) {
        return new LanguageID(ID_PREFIX + sm);
    }

    /** The SM number a language id names, or -1 if it is not one of ours. */
    public static int smOf(String languageId) {
        if (languageId == null || !languageId.startsWith(ID_PREFIX)) return -1;
        try {
            return Integer.parseInt(languageId.substring(ID_PREFIX.length()));
        } catch (NumberFormatException e) {
            return -1;
        }
    }

    /** Display name for an SM number, e.g. "sm_120". */
    public static String smName(int sm) {
        return "sm_" + sm;
    }

    /**
     * SM versions this installation has a language for, NEWEST FIRST -- which is
     * also the preference order used when a container carries cubins for several
     * of them.
     */
    public static int[] installedSms() {
        int[] hit = cached;
        if (hit != null) return hit;

        List<Integer> found = new ArrayList<>();
        try {
            for (LanguageDescription d :
                    DefaultLanguageService.getLanguageService().getLanguageDescriptions(false)) {
                int sm = smOf(d.getLanguageID().getIdAsString());
                if (sm >= 0) found.add(sm);
            }
        } catch (Throwable t) {   // service not ready yet -- fall back, do not cache
            found.clear();
        }
        boolean fromService = !found.isEmpty();
        if (!fromService) {
            for (int sm : FALLBACK_SMS) found.add(sm);
        }
        found.sort((a, b) -> Integer.compare(b, a));   // newest SM first
        int[] out = new int[found.size()];
        for (int i = 0; i < out.length; i++) out[i] = found.get(i);
        if (fromService) cached = out;
        return out;
    }

    /** True if {@code sm} has an installed language variant. */
    public static boolean isInstalled(int sm) {
        for (int s : installedSms()) {
            if (s == sm) return true;
        }
        return false;
    }
}
