from ultralytics import YOLO

def main():
    # 1. 사전 학습된 YOLOv8 모델 로드 (가볍고 빠른 nano 모델 사용)
    model = YOLO('yolov8n.pt')
    print("start. . .")
    results = model.train(
        data='C:/Users/airlab/Desktop/rake_detection/data.yaml', 
        epochs=50,
        imgsz=640,
        batch=16,
        device=0 
    )
    print("E N D")

if __name__ == '__main__':
    main()