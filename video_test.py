from ultralytics import YOLO

def main():
    model = YOLO('runs/detect/train/weights/best.pt')

    print("Video inferenc start...")
    results = model.predict(
        source='data.mp4', 
        save=True, 
        conf=0.5,
        device=0, 
        show=True 
    )

    print("\nE N D")
    print("결과 영상은 'runs/detect/predict' 폴더에 저장되었습니다.")

if __name__ == '__main__':
    main()