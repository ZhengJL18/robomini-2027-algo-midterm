#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct LightBar {
    double cx = 0.0;
    double cy = 0.0;
    double length = 0.0;
    double width = 0.0;
    double dirX = 0.0;
    double dirY = 0.0;
    double area = 0.0;
    cv::Point2f box[4];
};

struct BarPair {
    int i = -1;
    int j = -1;
    double midX = 0.0;
    double midY = 0.0;
    double span = 0.0;
    double axisX = 0.0;
    double axisY = 0.0;
    double score = 0.0;
};

struct TargetResult {
    std::string state;  // "PENDING" (Waiting) or "ACTIVE" (Activated)
    cv::Point2d center;
    cv::Rect bbox;
    std::vector<cv::Point2d> barCenters;
    double confidence = 0.0;
};

cv::Mat buildTeamMask(const cv::Mat& bgr, const cv::Mat& hsv, const std::string& team) {
    std::vector<cv::Mat> ch;
    cv::split(bgr, ch);
    cv::Mat b16, r16;
    ch[0].convertTo(b16, CV_16S);
    ch[2].convertTo(r16, CV_16S);

    cv::Mat hsvMask, diffMask;
    if (team == "blue") {
        cv::inRange(hsv, cv::Scalar(92, 85, 85), cv::Scalar(138, 255, 255), hsvMask);
        diffMask = (b16 - r16) >= 55;
    } else {
        cv::Mat m1, m2;
        cv::inRange(hsv, cv::Scalar(0, 85, 85), cv::Scalar(14, 255, 255), m1);
        cv::inRange(hsv, cv::Scalar(165, 85, 85), cv::Scalar(179, 255, 255), m2);
        cv::bitwise_or(m1, m2, hsvMask);
        diffMask = (r16 - b16) >= 55;
    }

    cv::Mat mask;
    cv::bitwise_and(hsvMask, diffMask, mask);
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
    return mask;
}

bool midpointIsUnlit(const cv::Mat& mask, double mx, double my) {
    const int ix = static_cast<int>(std::llround(mx));
    const int iy = static_cast<int>(std::llround(my));
    if (ix < 1 || iy < 1 || ix >= mask.cols - 1 || iy >= mask.rows - 1) {
        return false;
    }
    const cv::Mat patch = mask(cv::Rect(ix - 1, iy - 1, 3, 3));
    return cv::countNonZero(patch) <= 1;
}

cv::Rect bboxFromSpan(double cx, double cy, double span, int imgW, int imgH, double radiusRatio = 1.05) {
    // 物理靶板半径 97.5 mm / 相对灯条中心距 95.0 mm ≈ 1.026，取 1.05 紧凑包围完整圆靶
    const double halfSide = std::max(14.0, span * radiusRatio);
    const int rx0 = std::max(0, static_cast<int>(std::floor(cx - halfSide)));
    const int ry0 = std::max(0, static_cast<int>(std::floor(cy - halfSide)));
    const int rx1 = std::min(imgW - 1, static_cast<int>(std::ceil(cx + halfSide)));
    const int ry1 = std::min(imgH - 1, static_cast<int>(std::ceil(cy + halfSide)));
    return cv::Rect(rx0, ry0, std::max(1, rx1 - rx0 + 1), std::max(1, ry1 - ry0 + 1));
}

}  // namespace

int main(int argc, char* argv[]) {
    std::string inputPath = "target_waiting.png";
    std::string outputPath = "single_result.png";
    std::string maskPath = "mask.png";
    std::string teamArg = "auto";

    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--team=", 0) == 0) {
            teamArg = arg.substr(7);
        } else if (arg.rfind("--mask=", 0) == 0) {
            maskPath = arg.substr(7);
        } else {
            positional.push_back(arg);
        }
    }
    if (!positional.empty()) {
        inputPath = positional[0];
    }
    if (positional.size() >= 2) {
        outputPath = positional[1];
    }

    cv::Mat img = cv::imread(inputPath, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Error: Could not open image: " << inputPath << '\n';
        return 1;
    }

    std::cout << "Image: " << inputPath << " (" << img.cols << "x" << img.rows
              << ", ch=" << img.channels() << ")\n";

    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);

    std::string team = teamArg;
    cv::Mat mask;
    if (teamArg == "auto") {
        cv::Mat blueMask = buildTeamMask(img, hsv, "blue");
        cv::Mat redMask = buildTeamMask(img, hsv, "red");
        if (cv::countNonZero(redMask) > cv::countNonZero(blueMask)) {
            team = "red";
            mask = redMask;
        } else {
            team = "blue";
            mask = blueMask;
        }
    } else if (teamArg == "blue" || teamArg == "red") {
        mask = buildTeamMask(img, hsv, teamArg);
    } else {
        std::cerr << "Error: --team must be auto, blue, or red.\n";
        return 1;
    }

    if (!maskPath.empty()) {
        cv::imwrite(maskPath, mask);
    }

    // 1) Extract candidate light bars (scale- & rotation-invariant)
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    const double imgArea = static_cast<double>(img.cols) * static_cast<double>(img.rows);
    const double maxBarArea = std::max(4000.0, imgArea * 0.08);
    std::vector<LightBar> bars;
    for (const auto& cnt : contours) {
        const double area = cv::contourArea(cnt);
        if (area < 40.0 || area > maxBarArea) {
            continue;
        }
        const cv::RotatedRect rect = cv::minAreaRect(cnt);
        const double rw = static_cast<double>(rect.size.width);
        const double rh = static_cast<double>(rect.size.height);
        const double length = std::max(rw, rh);
        const double width = std::min(rw, rh);
        if (width < 2.0 || length < 8.0) {
            continue;
        }
        const double aspect = length / width;
        if (aspect < 1.15 || aspect > 4.8) {
            continue;
        }
        const double fillRatio = area / std::max(length * width, 1e-3);
        if (fillRatio < 0.45) {
            continue;
        }

        LightBar bar;
        const cv::Moments m = cv::moments(cnt);
        if (m.m00 > 1e-6) {
            bar.cx = m.m10 / m.m00;
            bar.cy = m.m01 / m.m00;
        } else {
            bar.cx = rect.center.x;
            bar.cy = rect.center.y;
        }
        bar.length = length;
        bar.width = width;
        bar.area = area;
        rect.points(bar.box);

        const cv::Point2f e0 = bar.box[1] - bar.box[0];
        const cv::Point2f e1 = bar.box[2] - bar.box[1];
        const double n0 = std::hypot(e0.x, e0.y);
        const double n1 = std::hypot(e1.x, e1.y);
        if (n0 >= n1) {
            bar.dirX = e0.x / std::max(n0, 1e-6);
            bar.dirY = e0.y / std::max(n0, 1e-6);
        } else {
            bar.dirX = e1.x / std::max(n1, 1e-6);
            bar.dirY = e1.y / std::max(n1, 1e-6);
        }
        bars.push_back(bar);
    }

    // 2) Pair collinear symmetric light bars (pointing toward target center with unlit midpoint)
    const double cosCollinear = std::cos(24.0 * kPi / 180.0);
    const double cosAxis = std::cos(24.0 * kPi / 180.0);
    std::vector<BarPair> pairs;
    for (int i = 0; i < static_cast<int>(bars.size()); ++i) {
        for (int j = i + 1; j < static_cast<int>(bars.size()); ++j) {
            const double dx = bars[j].cx - bars[i].cx;
            const double dy = bars[j].cy - bars[i].cy;
            const double span = std::hypot(dx, dy);
            if (span < 18.0) {
                continue;
            }
            const double lenRatio = std::max(bars[i].length, bars[j].length) /
                                    std::max(std::min(bars[i].length, bars[j].length), 1e-3);
            if (lenRatio > 1.65) {
                continue;
            }
            const double avgLen = 0.5 * (bars[i].length + bars[j].length);
            const double spanLenRatio = span / std::max(avgLen, 1e-3);
            if (spanLenRatio < 1.30 || spanLenRatio > 3.60) {
                continue;
            }
            const double ux = dx / span;
            const double uy = dy / span;
            const double dotIJ = std::abs(bars[i].dirX * bars[j].dirX + bars[i].dirY * bars[j].dirY);
            const double dotI = std::abs(bars[i].dirX * ux + bars[i].dirY * uy);
            const double dotJ = std::abs(bars[j].dirX * ux + bars[j].dirY * uy);
            if (dotIJ < cosAxis || dotI < cosCollinear || dotJ < cosCollinear) {
                continue;
            }
            const double mx = 0.5 * (bars[i].cx + bars[j].cx);
            const double my = 0.5 * (bars[i].cy + bars[j].cy);
            if (!midpointIsUnlit(mask, mx, my)) {
                continue;
            }
            BarPair p;
            p.i = i;
            p.j = j;
            p.midX = mx;
            p.midY = my;
            p.span = span;
            p.axisX = ux;
            p.axisY = uy;
            p.score = (1.0 - dotI) + (1.0 - dotJ) + (1.0 - dotIJ) +
                      0.25 * std::abs(spanLenRatio - 2.317) + 0.30 * (lenRatio - 1.0);
            pairs.push_back(p);
        }
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const BarPair& a, const BarPair& b) { return a.score < b.score; });

    // 3) Group orthogonal concentric pairs -> PENDING (Waiting, 4 bars); remaining -> ACTIVE (2 bars)
    struct CrossCand {
        double cost;
        int a;
        int b;
    };
    const double sinOrtho = std::sin(22.0 * kPi / 180.0);
    std::vector<CrossCand> crosses;
    for (int a = 0; a < static_cast<int>(pairs.size()); ++a) {
        for (int b = a + 1; b < static_cast<int>(pairs.size()); ++b) {
            const auto& pa = pairs[a];
            const auto& pb = pairs[b];
            if (pa.i == pb.i || pa.i == pb.j || pa.j == pb.i || pa.j == pb.j) {
                continue;
            }
            const double avgSpan = 0.5 * (pa.span + pb.span);
            const double centerDist = std::hypot(pa.midX - pb.midX, pa.midY - pb.midY);
            if (centerDist > 0.28 * avgSpan) {
                continue;
            }
            const double orthoDot = std::abs(pa.axisX * pb.axisX + pa.axisY * pb.axisY);
            if (orthoDot > sinOrtho) {
                continue;
            }
            const double spanRatio = std::max(pa.span, pb.span) /
                                     std::max(std::min(pa.span, pb.span), 1e-3);
            if (spanRatio > 1.35) {
                continue;
            }
            const double cost = pa.score + pb.score +
                                2.0 * (centerDist / std::max(avgSpan, 1e-3)) +
                                1.5 * orthoDot + 0.8 * (spanRatio - 1.0);
            crosses.push_back({cost, a, b});
        }
    }
    std::sort(crosses.begin(), crosses.end(),
              [](const CrossCand& x, const CrossCand& y) { return x.cost < y.cost; });

    std::vector<bool> used(bars.size(), false);
    std::vector<TargetResult> targets;

    for (const auto& c : crosses) {
        const auto& pa = pairs[c.a];
        const auto& pb = pairs[c.b];
        const std::vector<int> idxs = {pa.i, pa.j, pb.i, pb.j};
        bool conflict = false;
        for (int idx : idxs) {
            if (used[idx]) {
                conflict = true;
                break;
            }
        }
        if (conflict) {
            continue;
        }
        for (int idx : idxs) {
            used[idx] = true;
        }
        TargetResult t;
        t.state = "PENDING";
        double cx = 0.0, cy = 0.0;
        for (int idx : idxs) {
            cx += bars[idx].cx;
            cy += bars[idx].cy;
            t.barCenters.emplace_back(bars[idx].cx, bars[idx].cy);
        }
        t.center = cv::Point2d(cx * 0.25, cy * 0.25);
        t.bbox = bboxFromSpan(t.center.x, t.center.y, 0.5 * (pa.span + pb.span), img.cols, img.rows);
        t.confidence = std::clamp(std::exp(-0.45 * c.cost), 0.05, 0.99);
        targets.push_back(std::move(t));
    }

    for (const auto& p : pairs) {
        if (used[p.i] || used[p.j]) {
            continue;
        }
        used[p.i] = true;
        used[p.j] = true;
        TargetResult t;
        t.state = "ACTIVE";
        t.center = cv::Point2d(p.midX, p.midY);
        t.barCenters = {{bars[p.i].cx, bars[p.i].cy}, {bars[p.j].cx, bars[p.j].cy}};
        t.bbox = bboxFromSpan(t.center.x, t.center.y, p.span, img.cols, img.rows);
        t.confidence = std::clamp(std::exp(-0.55 * p.score), 0.05, 0.99);
        targets.push_back(std::move(t));
    }

    // 4) Annotate image cleanly
    cv::Mat vis = img.clone();
    const int minDim = std::min(img.cols, img.rows);
    const double scale = std::clamp(minDim / 650.0, 0.45, 1.30);
    const int boxThick = (minDim < 360) ? 2 : std::max(2, static_cast<int>(std::round(2.0 * scale)));
    const int txtThick = (minDim < 360) ? 1 : boxThick;

    std::cout << "Team: " << team << " | Candidate bars: " << bars.size()
              << " | Targets detected: " << targets.size() << '\n';

    if (targets.empty()) {
        std::cout << "  -> Status: OFF (Unselected / no valid target)\n";
        cv::putText(vis, "OFF (Unselected)", cv::Point(16, 36),
                    cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(120, 120, 120), txtThick, cv::LINE_AA);
    } else {
        for (size_t k = 0; k < targets.size(); ++k) {
            const auto& t = targets[k];
            const bool isPending = (t.state == "PENDING");
            const cv::Scalar color = isPending ? cv::Scalar(0, 210, 40) : cv::Scalar(0, 165, 255);
            const std::string tag = isPending ? "Waiting / PENDING (4 bars)"
                                              : "Activated / ACTIVE (2 bars)";
            std::ostringstream oss;
            oss << tag << " [" << std::fixed << std::setprecision(2) << t.confidence << "]";

            std::cout << "  [" << (k + 1) << "] " << oss.str()
                      << " center=(" << static_cast<int>(std::round(t.center.x)) << ", "
                      << static_cast<int>(std::round(t.center.y)) << ")"
                      << " bbox=(" << t.bbox.x << "," << t.bbox.y << ","
                      << t.bbox.width << "x" << t.bbox.height << ")\n";

            cv::rectangle(vis, t.bbox, color, boxThick);
            cv::circle(vis, cv::Point(static_cast<int>(std::round(t.center.x)),
                                      static_cast<int>(std::round(t.center.y))),
                       std::max(3, boxThick * 2), color, -1);
            for (const auto& bc : t.barCenters) {
                cv::circle(vis, cv::Point(static_cast<int>(std::round(bc.x)),
                                          static_cast<int>(std::round(bc.y))),
                           std::max(3, boxThick + 1), cv::Scalar(255, 255, 0), -1);
            }

            const std::string shortLabel = isPending ? "PENDING (Waiting)" : "ACTIVE (Activated)";
            int baseline = 0;
            const cv::Size txtSz = cv::getTextSize(shortLabel, cv::FONT_HERSHEY_SIMPLEX,
                                                   scale * 0.78, txtThick, &baseline);
            const int tx = std::clamp(t.bbox.x + 2, 4, std::max(4, vis.cols - txtSz.width - 8));
            const int ty = (t.bbox.y - txtSz.height - 10 >= 0)
                               ? (t.bbox.y - 6)
                               : std::min(vis.rows - 8, t.bbox.y + txtSz.height + 10);
            cv::rectangle(vis, cv::Point(tx - 4, ty - txtSz.height - 4),
                          cv::Point(tx + txtSz.width + 4, ty + baseline + 2), color, -1);
            cv::putText(vis, shortLabel, cv::Point(tx, ty),
                        cv::FONT_HERSHEY_SIMPLEX, scale * 0.78, cv::Scalar(15, 15, 15),
                        txtThick, cv::LINE_AA);
        }
    }

    if (!cv::imwrite(outputPath, vis)) {
        std::cerr << "Error: Failed to write output image: " << outputPath << '\n';
        return 1;
    }
    std::cout << "Saved annotated output to: " << outputPath << '\n';
    return 0;
}
