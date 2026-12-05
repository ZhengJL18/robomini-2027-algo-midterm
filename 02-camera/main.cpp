#include <charconv>
#include <iostream>
#include <string_view>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

int main(int argc, char* argv[]) {
    int cameraIndex = 0;
    if (argc == 2) {
        const std::string_view argument{argv[1]};
        const auto end = argument.data() + argument.size();
        const auto result = std::from_chars(argument.data(), end, cameraIndex);
        if (result.ec != std::errc{} || result.ptr != end || cameraIndex < 0) {
            std::cerr << "Camera index must be a nonnegative integer.\n";
            return 1;
        }
    } else if (argc > 2) {
        std::cerr << "Usage: robomini_camera [camera-index]\n";
        return 1;
    }

    try {
        cv::VideoCapture camera(cameraIndex);
        if (!camera.isOpened()) {
            std::cerr << "Cannot open camera " << cameraIndex << ".\n";
            return 1;
        }

        constexpr char windowName[] = "RoboMini Camera (Esc to exit)";
        cv::Mat frame;
        while (camera.read(frame) && !frame.empty()) {
            cv::imshow(windowName, frame);
            const int key = cv::waitKey(1);
            if (key == 27 || cv::getWindowProperty(windowName, cv::WND_PROP_VISIBLE) < 1) {
                return 0;
            }
        }

        std::cerr << "No frame received from camera " << cameraIndex << ".\n";
        return 1;
    } catch (const cv::Exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
