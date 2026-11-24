import cv2, os
from predict import predict, load_model
load_model("best_model.pth")
f = sorted(os.listdir("test_images"))[0]
img = cv2.imread("test_images/" + f)
out, conf = predict(img)
print("file:", f, "| confidence:", round(conf, 3), "| shape:", out.shape)
cv2.imshow("result", out); cv2.waitKey(0)