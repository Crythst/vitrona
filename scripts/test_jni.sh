#!/bin/sh
# Builds the JNI library, compiles the Java wrapper/demo and renders docs/jni_demo.png.
set -eu
cd "$(dirname "$0")/.."

cargo build -p vitrona-jni --offline
rm -rf java/build
mkdir -p java/build
javac -d java/build java/org/vitrona/VitronaNative.java java/org/vitrona/JniDemo.java
java -Djava.library.path=target/debug -cp java/build org.vitrona.JniDemo docs/jni_demo.png 960 540

echo "JNI demo output: docs/jni_demo.png"
