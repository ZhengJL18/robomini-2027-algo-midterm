#include<iostream>
#include<cmath>
using namespace std;
#include<opencv2/imgcodecs.hpp>
#include<opencv2/imgproc.hpp> 
int main(int argc, char* argv[]) {
    const char* filename = argc > 1 ? argv[1] : "target_waiting.png";
    cv::Mat img = cv::imread(filename);
    if(img.empty()){
    cout<<"Could not open waiting.png\n";
    return 1;
    }
    cout<<"Width:"<<img.cols<<'\n';
    cout<<"Height:"<<img.rows<<'\n';
    cout<<"Channels:"<<img.channels()<<'\n';
    cv::resize(img, img, cv::Size(320, 320));
    cv::Mat hsv;
    cv::cvtColor(img,hsv,cv::COLOR_BGR2HSV);
    cv::Mat mask;
    cv::inRange(hsv,cv::Scalar(90,80,80),cv::Scalar(140,255,255),mask);
    cv::imwrite("mask.png",mask);
    cv::Rect lightArea(0, 0, mask.cols, mask.rows);
cv::Mat lightMask = mask(lightArea);
const cv::Rect panels[] = {lightArea};

for (int i = 0; i < 1; ++i) {
    cv::Mat labels, stats, centers;
    int total = cv::connectedComponentsWithStats(
        lightMask(panels[i]), labels, stats, centers);

    int litBars = 0;
    bool leftLit = false;
bool rightLit = false;
double middleX = panels[i].width / 2.0;
double middleY = panels[i].height / 2.0;
    for (int label = 1; label < total; ++label) {
        int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area >= 100) {
            ++litBars;
            double x = centers.at<double>(label, 0);
double y = centers.at<double>(label, 1);

if (std::abs(y - middleY) <= 35) {
    if (x < middleX) {
        leftLit = true;
    } else if (x > middleX) {
        rightLit = true;
    }
}
        }
    }

    cout << "Panel " << i + 1 << ": " << litBars << " lit bars\n";
    const char* status = "Unknown";
if (litBars == 0) {
    status = "Unselected";
} else if (litBars == 4) {
    status = "Waiting";
} else if (litBars == 2 && leftLit && rightLit) {
    status = "Activated";
}

cv::Rect box = panels[i];
box.x += lightArea.x;
box.y += lightArea.y;

cv::Scalar green(0, 160, 0);
cv::rectangle(img, box, green, 2);
cv::putText(img, status, cv::Point(box.x + 12, box.y + 30),
            cv::FONT_HERSHEY_SIMPLEX, 0.9, green, 2);
}
cv::imwrite("single_result.png", img);
    }