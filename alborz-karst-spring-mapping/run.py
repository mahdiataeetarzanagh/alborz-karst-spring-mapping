from check import verify
from figures import performance, residuals, coverage

if __name__ == '__main__':
    verify()
    performance()
    residuals()
    coverage()
    print('Generated PDF and 600 dpi PNG files in build/.')
