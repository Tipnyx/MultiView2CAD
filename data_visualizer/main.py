import sys
from PyQt5.QtWidgets import QApplication
from test_data_viewer import TestDataViewer

if __name__ == "__main__":
    app = QApplication(sys.argv)
    viewer = TestDataViewer()
    viewer.show() # show() 是QWidget的方法，用于显示窗口
    sys.exit(app.exec_())