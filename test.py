from ultralytics import YOLO

def main():
    model = YOLO('runs/detect/train/weights/best.pt')

    print("Test start . ..")

    metrics = model.val(
        data='C:/Users/airlab/Desktop/rake_detection/data.yaml',
        split='test', 
        device=0
    )

    print("\nE N D")
    print(f"mAP50 (정확도 지표): {metrics.box.map50:.4f}")
    print("상세 결과 이미지는 'runs/detect/val' 폴더에 저장되었습니다.")

if __name__ == '__main__':
    main()