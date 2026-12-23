// Writes the ImageJ goldens the plugin contract's selection and measurement
// tests compare against: which pixels ImageJ counts as inside a polygon, a wide
// polyline, a set of points and an ellipse, and what its Measure command
// reports for them on 8-bit, 16-bit and 32-bit images.
//
// CI never runs this; it reads what it wrote, committed beside it. Run it again
// only to change the cases, with the Fiji the goldens came from (ImageJ 1.54p)
// and the JDK that Fiji bundles, from this directory, in Git Bash:
//
//   FIJI=~/AppData/Local/Programs/Fiji
//   JDK=$(ls -d "$FIJI"/java/win64/*/bin)
//   OUT=$(mktemp -d)
//   "$JDK/javac" -d "$OUT" -cp "$FIJI/jars/ij-1.54p.jar" Goldens.java
//   MSYS2_ARG_CONV_EXCL="*" "$JDK/java" -Djava.awt.headless=true \
//       -cp "$(cygpath -w "$FIJI/jars/ij-1.54p.jar");$(cygpath -w "$OUT")" Goldens .
//
// (Without MSYS2_ARG_CONV_EXCL, Git Bash rewrites the `;` in the class path and
// java cannot find ImageJ.)
//
// Every vertex is a pixel corner, as the contract has them: (x, y) is the
// top-left corner of pixel (x, y). ImageJ's polygons and ovals use the same
// convention. Its lines do not: a line's integer coordinate is a pixel centre,
// so a polyline is handed to ImageJ half a pixel up and to the left, which is
// the same line on the image. Its point coordinates name pixels, which is what
// the contract's corner of that pixel names too.
//
// The images are made from formulas, not files, so the Rust side builds the
// same samples without a TIFF reader (the contract crate has no dependencies).
//
// The last cases are where the contract knowingly differs from ImageJ: a
// polyline with a vertex repeated. ImageJ takes a direction from the segment
// of no length, gets NaN, and loses the end cap or the bevel at that vertex;
// the contract drops the repeat. Their masks are written so the Rust side can
// pin the difference; they are not measured.

import ij.ImagePlus;
import ij.gui.OvalRoi;
import ij.gui.PointRoi;
import ij.gui.PolygonRoi;
import ij.gui.Roi;
import ij.measure.Calibration;
import ij.measure.Measurements;
import ij.measure.ResultsTable;
import ij.plugin.filter.Analyzer;
import ij.process.ByteProcessor;
import ij.process.FloatPolygon;
import ij.process.FloatProcessor;
import ij.process.ImageProcessor;
import ij.process.ShortProcessor;

import java.awt.Rectangle;
import java.io.File;
import java.io.PrintWriter;
import java.util.ArrayList;
import java.util.List;

public class Goldens {
    static final int W = 48;
    static final int H = 40;

    static final class Case {
        final String name;
        final String kind;
        final int lineWidth;
        final int[] v;
        /** Whether the contract covers the same pixels, so the case is measured. */
        boolean same = true;

        Case(String name, String kind, int lineWidth, int... v) {
            this.name = name;
            this.kind = kind;
            this.lineWidth = lineWidth;
            this.v = v;
        }

        /** A case the contract knowingly covers differently from ImageJ. */
        static Case differs(String name, String kind, int lineWidth, int... v) {
            Case c = new Case(name, kind, lineWidth, v);
            c.same = false;
            return c;
        }

        int n() {
            return v.length / 2;
        }

        /** The selection as ImageJ builds it; a polyline already turned into its area. */
        Roi roi() {
            int n = n();
            switch (kind) {
                case "polygon": {
                    int[] xs = new int[n], ys = new int[n];
                    for (int i = 0; i < n; i++) {
                        xs[i] = v[2 * i];
                        ys[i] = v[2 * i + 1];
                    }
                    return new PolygonRoi(xs, ys, n, Roi.POLYGON);
                }
                case "polyline": {
                    float[] xs = new float[n], ys = new float[n];
                    for (int i = 0; i < n; i++) {
                        xs[i] = v[2 * i] - 0.5f;
                        ys[i] = v[2 * i + 1] - 0.5f;
                    }
                    Roi line = new PolygonRoi(new FloatPolygon(xs, ys, n), Roi.POLYLINE);
                    line.setStrokeWidth(lineWidth);
                    return Roi.convertLineToArea(line);
                }
                case "points": {
                    int[] xs = new int[n], ys = new int[n];
                    for (int i = 0; i < n; i++) {
                        xs[i] = v[2 * i];
                        ys[i] = v[2 * i + 1];
                    }
                    return new PointRoi(xs, ys, n);
                }
                case "ellipse":
                    return new OvalRoi(v[0], v[1], v[2] - v[0], v[3] - v[1]);
                default:
                    throw new IllegalArgumentException(kind);
            }
        }
    }

    static List<Case> cases() {
        List<Case> c = new ArrayList<>();
        // Edges at 45 degrees run through pixel centres, where the rule for a
        // centre exactly on an edge decides.
        c.add(new Case("triangle_45", "polygon", 0, 2, 2, 20, 2, 2, 20));
        c.add(new Case("concave", "polygon", 0, 5, 5, 30, 8, 18, 14, 33, 30, 4, 26, 12, 15));
        // Self-intersecting: even-odd leaves the pentagon in the middle out.
        c.add(new Case("pentagram", "polygon", 0, 24, 2, 31, 24, 12, 10, 36, 10, 17, 24));
        c.add(new Case("shallow", "polygon", 0, 1, 30, 46, 33, 40, 39, 3, 38));
        c.add(new Case("clipped", "polygon", 0, -5, -3, 10, -2, 8, 9, -4, 12));
        c.add(new Case("rectilinear", "polygon", 0, 30, 12, 44, 12, 44, 26, 38, 26, 38, 18, 30, 18));
        c.add(new Case("sliver", "polygon", 0, 6, 33, 41, 34, 6, 35));
        c.add(new Case("past_far_edges", "polygon", 0, 40, 30, 60, 31, 50, 50, 38, 45));
        c.add(new Case("thin_diagonal", "polyline", 1, 3, 3, 20, 10));
        c.add(new Case("thin_on_a_corner_row", "polyline", 1, 5, 20, 30, 20));
        c.add(new Case("zigzag", "polyline", 3, 4, 35, 15, 22, 30, 30, 44, 5));
        c.add(new Case("vertical_even", "polyline", 2, 10, 5, 10, 30));
        c.add(new Case("right_angle", "polyline", 5, 20, 15, 35, 15, 35, 30));
        c.add(new Case("steep_turns", "polyline", 4, 8, 8, 14, 30, 22, 9, 27, 28, 33, 12));
        c.add(new Case("odd_width_diagonal", "polyline", 7, 6, 6, 40, 31));
        c.add(new Case("off_the_edge", "polyline", 4, 0, 0, 12, 6, 2, 16));
        c.add(new Case("points", "points", 0, 3, 4, 3, 4, 40, 2, 0, 0, 47, 39, 20, 21));
        c.add(new Case("ellipse_odd", "ellipse", 0, 2, 3, 11, 10));
        c.add(new Case("ellipse_thin", "ellipse", 0, 10, 10, 11, 15));
        c.add(new Case("ellipse_wide", "ellipse", 0, 5, 20, 25, 35));
        c.add(new Case("circle_even", "ellipse", 0, 30, 2, 42, 14));
        c.add(new Case("circle_odd", "ellipse", 0, 31, 22, 44, 35));
        c.add(new Case("ellipse_whole", "ellipse", 0, 0, 0, 48, 40));
        c.add(Case.differs("repeat_at_end", "polyline", 3, 6, 30, 26, 35, 26, 35));
        c.add(Case.differs("repeat_in_the_middle", "polyline", 5, 8, 8, 24, 8, 24, 8, 30, 24));
        c.add(Case.differs("repeat_at_the_start", "polyline", 3, 30, 30, 30, 30, 44, 20));
        return c;
    }

    /** Which pixels of a W x H image the selection covers. */
    static boolean[][] mask(Roi roi) {
        boolean[][] m = new boolean[H][W];
        Rectangle b = roi.getBounds();
        ImageProcessor mp = roi.getMask();
        for (int y = 0; y < b.height; y++) {
            for (int x = 0; x < b.width; x++) {
                if (mp != null && mp.get(x, y) == 0) {
                    continue;
                }
                int ix = b.x + x, iy = b.y + y;
                if (ix >= 0 && iy >= 0 && ix < W && iy < H) {
                    m[iy][ix] = true;
                }
            }
        }
        return m;
    }

    static void writeMasks(File dir, List<Case> cases) throws Exception {
        try (PrintWriter out = new PrintWriter(new File(dir, "masks.txt"), "UTF-8")) {
            out.print("# ImageJ " + ij.IJ.getVersion() + " masks, written by Goldens.java; do not edit.\n");
            out.print("# image W H, then per case: case NAME KIND LINE_WIDTH X,Y..., its spans\n");
            out.print("# (span Y X0 X1, X1 exclusive) and end. Vertices are pixel corners.\n");
            out.print("image " + W + " " + H + "\n");
            for (Case c : cases) {
                StringBuilder head = new StringBuilder("case " + c.name + " " + c.kind + " " + c.lineWidth);
                for (int i = 0; i < c.n(); i++) {
                    head.append(' ').append(c.v[2 * i]).append(',').append(c.v[2 * i + 1]);
                }
                out.print(head + "\n");
                boolean[][] m = mask(c.roi());
                for (int y = 0; y < H; y++) {
                    int x = 0;
                    while (x < W) {
                        if (!m[y][x]) {
                            x++;
                            continue;
                        }
                        int x0 = x;
                        while (x < W && m[y][x]) {
                            x++;
                        }
                        out.print("span " + y + " " + x0 + " " + x + "\n");
                    }
                }
                out.print("end\n");
            }
        }
    }

    // The formulas the Rust side repeats; see the module that reads these files.
    static ImagePlus u8() {
        ByteProcessor ip = new ByteProcessor(W, H);
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                ip.set(x, y, (x * 7 + y * 13 + (x * y) % 11) % 256);
            }
        }
        ImagePlus imp = new ImagePlus("u8", ip);
        Calibration cal = imp.getCalibration();
        cal.pixelWidth = 0.5;
        cal.pixelHeight = 0.25;
        cal.setUnit("micron");
        return imp;
    }

    static ImagePlus u16() {
        ShortProcessor ip = new ShortProcessor(W, H);
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                ip.set(x, y, (x * 1031 + y * 7919 + x * y * 37) % 65536);
            }
        }
        ImagePlus imp = new ImagePlus("u16", ip);
        Calibration cal = imp.getCalibration();
        cal.pixelWidth = 0.5;
        cal.pixelHeight = 0.25;
        cal.setUnit("micron");
        cal.setFunction(Calibration.STRAIGHT_LINE, new double[] {-100.0, 0.5}, "gray value");
        return imp;
    }

    static ImagePlus f32() {
        FloatProcessor ip = new FloatProcessor(W, H);
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                ip.setf(x, y, (float) ((x * 37.0 - y * 53.0 + x * y * 0.25) / 7.0));
            }
        }
        // ImageJ leaves samples that are not numbers out of its statistics.
        ip.setf(20, 20, Float.NaN);
        ip.setf(21, 20, Float.POSITIVE_INFINITY);
        ImagePlus imp = new ImagePlus("f32", ip);
        Calibration cal = imp.getCalibration();
        cal.pixelWidth = 2.0;
        cal.pixelHeight = 3.0;
        cal.setUnit("um");
        return imp;
    }

    static void writeMeasure(File dir, String name, ImagePlus imp, List<Case> cases) throws Exception {
        int measurements = Measurements.AREA | Measurements.MEAN | Measurements.STD_DEV
                | Measurements.MIN_MAX | Measurements.CENTROID | Measurements.INTEGRATED_DENSITY;
        ResultsTable rt = new ResultsTable();
        List<String> names = new ArrayList<>();
        for (Case c : cases) {
            if (c.kind.equals("points")) {
                continue; // ImageJ measures each point on a row of its own
            }
            if (!c.same) {
                continue; // other pixels, so other numbers
            }
            imp.setRoi(c.roi());
            new Analyzer(imp, measurements, rt).measure();
            names.add(c.name);
        }
        String[] headings = rt.getHeadings();
        try (PrintWriter out = new PrintWriter(new File(dir, "measure-" + name + ".csv"), "UTF-8")) {
            StringBuilder head = new StringBuilder("Case");
            List<String> kept = new ArrayList<>();
            for (String h : headings) {
                if (h.trim().isEmpty() || h.equals("Label")) {
                    continue;
                }
                kept.add(h);
                head.append(',').append(h);
            }
            out.print(head + "\n");
            for (int row = 0; row < names.size(); row++) {
                StringBuilder line = new StringBuilder(names.get(row));
                for (String h : kept) {
                    line.append(',').append(Double.toString(rt.getValue(h, row)));
                }
                out.print(line + "\n");
            }
        }
    }

    public static void main(String[] args) throws Exception {
        File dir = new File(args.length > 0 ? args[0] : ".");
        List<Case> cases = cases();
        writeMasks(dir, cases);
        writeMeasure(dir, "u8", u8(), cases);
        writeMeasure(dir, "u16", u16(), cases);
        writeMeasure(dir, "f32", f32(), cases);
    }
}
