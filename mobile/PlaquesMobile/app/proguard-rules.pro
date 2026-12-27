# OpenCV et ONNX Runtime : classes appelees depuis le code natif (JNI)
-keep class org.opencv.** { *; }
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**
