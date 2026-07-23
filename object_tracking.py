"""
مشروع: تتبع الكائنات (Object Tracking) باستخدام OpenCV
------------------------------------------------------
يدعم المشروع طريقتين للتتبع:

1) التتبع اليدوي (manual):
   يحدد المستخدم الكائن بالماوس (سحب مربع) ثم يتتبعه البرنامج تلقائياً
   باستخدام خوارزميات: CSRT / KCF / MOSSE.

2) التتبع بالألوان (color):
   ينقر المستخدم على الكائن مرة واحدة، فيأخذ البرنامج لون تلك النقطة
   ويتتبع أي منطقة في الفيديو تطابق هذا اللون تلقائياً في كل إطار،
   بدون الحاجة لإعادة التحديد حتى لو خرج الكائن وعاد للمشهد.

إمكانية إضافية: حفظ الفيديو الناتج (مع رسم التتبع عليه) كملف MP4.

طريقة التشغيل:
    python object_tracking.py                              -> كاميرا + تتبع يدوي (CSRT)
    python object_tracking.py --source video.mp4            -> تتبع على ملف فيديو
    python object_tracking.py --tracker kcf                 -> اختيار خوارزمية تتبع يدوي
    python object_tracking.py --mode color                  -> التتبع التلقائي بالألوان
    python object_tracking.py --mode color --save            -> تتبع بالألوان + حفظ الفيديو الناتج
    python object_tracking.py --save --output out.mp4        -> حفظ الناتج باسم مخصص

أثناء التشغيل (وضع manual):
    - اسحب مربع حول الكائن ثم اضغط ENTER أو SPACE.
    - اضغط "r" لإعادة تحديد كائن جديد في أي وقت.

أثناء التشغيل (وضع color):
    - انقر بزر الماوس الأيسر على الكائن المطلوب تتبع لونه.
    - اضغط "r" لإلغاء التحديد الحالي واختيار لون جديد.

في الوضعين:
    - اضغط "q" للخروج من البرنامج.
"""

import cv2
import argparse
import time
import numpy as np


# ---------------------------------------------------------------------------
# أدوات التتبع اليدوي (Manual Tracking)
# ---------------------------------------------------------------------------

def build_tracker(tracker_type: str):
    """إنشاء كائن التتبع (Tracker) حسب النوع المطلوب."""
    tracker_type = tracker_type.upper()

    # في إصدارات OpenCV الحديثة (contrib) الخوارزميات موجودة مباشرة في cv2
    # أو داخل cv2.legacy حسب الإصدار، لذلك نتحقق من الاثنين لضمان التوافق.
    if tracker_type == "CSRT":
        if hasattr(cv2, "TrackerCSRT_create"):
            return cv2.TrackerCSRT_create()
        return cv2.legacy.TrackerCSRT_create()

    elif tracker_type == "KCF":
        if hasattr(cv2, "TrackerKCF_create"):
            return cv2.TrackerKCF_create()
        return cv2.legacy.TrackerKCF_create()

    elif tracker_type == "MOSSE":
        if hasattr(cv2, "TrackerMOSSE_create"):
            return cv2.TrackerMOSSE_create()
        return cv2.legacy.TrackerMOSSE_create()

    else:
        raise ValueError(f"نوع التتبع غير مدعوم: {tracker_type}")


# ---------------------------------------------------------------------------
# أدوات التتبع بالألوان (Color Tracking)
# ---------------------------------------------------------------------------

# نطاق تسامح اللون حول القيمة الملتقطة (Hue / Saturation / Value)
HUE_TOLERANCE = 10
SAT_MIN, SAT_MAX = 60, 255
VAL_MIN, VAL_MAX = 60, 255

# متغيرات مشتركة مع دالة الماوس (Mouse Callback)
selected_hsv = None  # (H, S, V) للنقطة التي ضغط عليها المستخدم
last_frame_hsv = None  # آخر إطار محوّل إلى HSV، يُستخدم وقت الضغط بالماوس


def on_mouse_click(event, x, y, flags, param):
    """يلتقط لون البكسل الذي ضغط عليه المستخدم لبدء التتبع اللوني."""
    global selected_hsv, last_frame_hsv
    if event == cv2.EVENT_LBUTTONDOWN and last_frame_hsv is not None:
        selected_hsv = last_frame_hsv[y, x].tolist()
        print(f"تم اختيار اللون HSV = {selected_hsv} عند النقطة ({x}, {y})")


def get_color_mask(frame_hsv):
    """إنشاء قناع (Mask) للون المحدد ضمن نطاق التسامح."""
    h, s, v = selected_hsv
    lower = np.array([max(h - HUE_TOLERANCE, 0), SAT_MIN, VAL_MIN])
    upper = np.array([min(h + HUE_TOLERANCE, 179), SAT_MAX, VAL_MAX])
    mask = cv2.inRange(frame_hsv, lower, upper)

    # عمليات مورفولوجية لتنظيف الضوضاء من القناع
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=2)
    return mask


def track_by_color(frame, frame_hsv):
    """يبحث عن أكبر منطقة تطابق اللون المحدد ويرسم مربعاً حولها."""
    mask = get_color_mask(frame_hsv)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 300:  # تجاهل المناطق الصغيرة جداً (ضوضاء)
            x, y, w, h = cv2.boundingRect(largest)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, "Tracking (Color)", (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            return True
    return False


# ---------------------------------------------------------------------------
# البرنامج الرئيسي
# ---------------------------------------------------------------------------

def main():
    global last_frame_hsv, selected_hsv

    parser = argparse.ArgumentParser(description="مشروع تتبع الكائنات باستخدام OpenCV")
    parser.add_argument("--source", type=str, default="0",
                         help="مصدر الفيديو: 0 لكاميرا الحاسوب، أو مسار ملف فيديو")
    parser.add_argument("--tracker", type=str, default="CSRT",
                         help="خوارزمية التتبع اليدوي: CSRT / KCF / MOSSE (تُستخدم فقط مع --mode manual)")
    parser.add_argument("--mode", type=str, default="manual", choices=["manual", "color"],
                         help="طريقة التتبع: manual (تحديد يدوي) أو color (تتبع تلقائي بالألوان)")
    parser.add_argument("--save", action="store_true",
                         help="حفظ الفيديو الناتج (مع رسم التتبع) كملف MP4")
    parser.add_argument("--output", type=str, default="output.mp4",
                         help="اسم/مسار ملف الفيديو الناتج عند استخدام --save")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("خطأ: تعذر فتح مصدر الفيديو/الكاميرا.")
        return

    window_name = "Object Tracking - OpenCV"
    cv2.namedWindow(window_name)
    if args.mode == "color":
        cv2.setMouseCallback(window_name, on_mouse_click)

    # إعداد كاتب الفيديو (VideoWriter) إذا طُلب حفظ الناتج
    writer = None
    if args.save:
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        print(f"سيتم حفظ الفيديو الناتج في: {args.output}")

    # متغيرات وضع التتبع اليدوي
    tracker = None
    tracking_enabled = False

    fps_start_time = time.time()
    frame_count = 0
    fps_display = 0.0

    if args.mode == "manual":
        print("تعليمات: اسحب مربع حول الكائن ثم اضغط ENTER. اضغط 'r' لإعادة التحديد و 'q' للخروج.")
    else:
        print("تعليمات: انقر على الكائن لبدء تتبع لونه. اضغط 'r' لاختيار لون جديد و 'q' للخروج.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("انتهى الفيديو أو تعذرت قراءة الإطار.")
            break

        # حساب معدل الإطارات في الثانية (FPS)
        frame_count += 1
        elapsed = time.time() - fps_start_time
        if elapsed >= 1.0:
            fps_display = frame_count / elapsed
            frame_count = 0
            fps_start_time = time.time()

        if args.mode == "manual":
            if tracking_enabled and tracker is not None:
                success, box = tracker.update(frame)
                if success:
                    x, y, w, h = [int(v) for v in box]
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, "Tracking", (x, max(y - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "Lost - press 'r' to re-select", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:  # mode == "color"
            last_frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            if selected_hsv is not None:
                found = track_by_color(frame, last_frame_hsv)
                if not found:
                    cv2.putText(frame, "Color not found", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "Click on an object to track its color", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.putText(frame, f"FPS: {fps_display:.1f}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        mode_label = args.tracker.upper() if args.mode == "manual" else "COLOR"
        cv2.putText(frame, f"Mode: {mode_label}", (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        if writer is not None:
            writer.write(frame)

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("r"):
            if args.mode == "manual":
                box = cv2.selectROI(window_name, frame, fromCenter=False, showCrosshair=True)
                if box[2] > 0 and box[3] > 0:
                    tracker = build_tracker(args.tracker)
                    tracker.init(frame, box)
                    tracking_enabled = True
            else:
                selected_hsv = None
                print("تم إلغاء التحديد. انقر على كائن جديد لتتبع لونه.")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
