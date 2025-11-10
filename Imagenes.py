# Importación de librerías
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
import os

# Cargar una imagen de tu elección
ruta_imagen = './imagenes/image.png' 

# Leer la imagen en escala de grises
imagen = cv2.imread(ruta_imagen, cv2.IMREAD_GRAYSCALE)

# Verificar si la imagen se cargó correctamente
if imagen is None:
    print(" No se pudo leer la imagen. Verifica la ruta.")
    # Crear una imagen de ejemplo
    imagen = np.random.randint(0, 255, (300, 400), dtype=np.uint8)
else:
    print("Imagen cargada correctamente")

# Aplicar los tres filtros

# 1. FILTRO SUAVIZADO (promedio)
print("Aplicando filtro suavizado...")
kernel_suavizado = np.array([[1, 1, 1],
                            [1, 1, 1],
                            [1, 1, 1]]) / 9.0
img_suavizada = cv2.filter2D(imagen, -1, kernel_suavizado)

# 2. FILTRO REALCE (sharpen)
print("Aplicando filtro de realce...")
kernel_realce = np.array([[0, -1, 0],
                         [-1, 5, -1],
                         [0, -1, 0]])
img_realzada = cv2.filter2D(imagen, -1, kernel_realce)

# 3. FILTRO BORDES (Laplaciano)
print("Aplicando detección de bordes...")
kernel_bordes = np.array([[-1, -1, -1],
                         [-1, 8, -1],
                         [-1, -1, -1]])
img_bordes = convolve2d(imagen, kernel_bordes, mode='same', boundary='fill', fillvalue=0)
img_bordes = cv2.normalize(img_bordes, None, 0, 255, cv2.NORM_MINMAX)
img_bordes = np.uint8(img_bordes)

# Guardar las imágenes resultantes
print("Guardando imágenes...")
cv2.imwrite('./resultados/suavizada.png', img_suavizada)
cv2.imwrite('./resultados/realzada.png', img_realzada)
cv2.imwrite('./resultados/bordes.png', img_bordes)
print(" Imágenes guardadas: suavizada.png, realzada.png, bordes.png")

# Mostrar las tres imágenes juntas con matplotlib
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(img_suavizada, cmap='gray')
plt.title('Suavizada')
plt.axis('off')

plt.subplot(1,3,2)
plt.imshow(img_realzada, cmap='gray')
plt.title('Realzada')
plt.axis('off')

plt.subplot(1,3,3)
plt.imshow(img_bordes, cmap='gray')
plt.title('Bordes')
plt.axis('off')

plt.tight_layout()
plt.show()

print(" Ejercicio completado exitosamente!")