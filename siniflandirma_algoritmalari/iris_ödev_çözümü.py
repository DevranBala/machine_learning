

#1.kutuphaneler
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

veriler = pd.read_excel(r"C:\Users\DEVRAN\Downloads\Iris (1).xls")

print(veriler)

x = veriler.iloc[:,1:4].values #bağımsız değişkenler(1.sütundan 4.sütuna kadar 4 dahil değil ekle)
y = veriler.iloc[:,-1].values #bağımlı değişken(son sütunu ekle)
print(y)

#verilerin egitim ve test icin bolunmesi
from sklearn.model_selection import train_test_split

x_train, x_test,y_train,y_test = train_test_split(x,y,test_size=0.33, random_state=0)

#verilerin olceklenmesi
from sklearn.preprocessing import StandardScaler

sc=StandardScaler()

X_train = sc.fit_transform(x_train)
X_test = sc.transform(x_test)

#lojistik regresyon

from sklearn.linear_model import LogisticRegression
logr = LogisticRegression(random_state=0)
logr.fit(X_train,y_train) #eğitim

y_pred = logr.predict(X_test) #tahmin


#karmaşıklık matrisi

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test,y_pred)
print("LR")
print(cm)


#k-nn algoritması

from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=1, metric='minkowski')
knn.fit(X_train,y_train)

y_pred = knn.predict(X_test)

cm = confusion_matrix(y_test,y_pred)
print("KNN")
print(cm)


#svm ile sınıflandırma(Svm classifier)

from sklearn.svm import SVC
svc = SVC(kernel='poly')
svc.fit(X_train,y_train)

y_pred = svc.predict(X_test)

cm = confusion_matrix(y_test,y_pred)
print('SVC')
print(cm)


#naive bayes teoremi

from sklearn.naive_bayes import GaussianNB
gnb = GaussianNB()
gnb.fit(X_train, y_train)

y_pred = gnb.predict(X_test)

cm = confusion_matrix(y_test,y_pred)
print('GNB')
print(cm)

#karar ağaçları ile sınıflandırma

from sklearn.tree import DecisionTreeClassifier
dtc = DecisionTreeClassifier(criterion = 'entropy')

dtc.fit(X_train,y_train)
y_pred = dtc.predict(X_test)

cm = confusion_matrix(y_test,y_pred)
print('DTC')
print(cm)

#rassal ağaçlar ile sınıflandırma

from sklearn.ensemble import RandomForestClassifier
rfc = RandomForestClassifier(n_estimators=10, criterion = 'entropy')
rfc.fit(X_train,y_train)

y_pred = rfc.predict(X_test)
cm = confusion_matrix(y_test,y_pred)
print('RFC')
print(cm)


    
# 7. ROC , TPR, FPR değerleri 

y_proba = rfc.predict_proba(X_test)
print(y_test)
print(y_proba[:,0])

from sklearn import metrics
fpr , tpr , thold = metrics.roc_curve(y_test,y_proba[:,0],pos_label='e')
print(fpr)
print(tpr)

#📌 4. Bu ROC ile Ne Yapmak İstiyoruz?
# Modelimizin sınıf 0 (veya istediğimiz sınıf) için eşik değiştikçe nasıl performans gösterdiğini görmek istiyoruz.
# Hedefimiz: En iyi TPR’yi, en az FPR ile yakalayabilmek.


# 👑 Özetle:
# -Terim-   	      -Anlamı-
#predict_proba	      Sınıf olasılıklarını verir
#roc_curve	          Eşik değiştikçe TPR-FPR hesaplar
#tpr	              Gerçek pozitifi yakalama oranı
#fpr	              Yanlış alarm oranı
#AUC	              ROC eğrisinin altındaki alan; model kalitesi
