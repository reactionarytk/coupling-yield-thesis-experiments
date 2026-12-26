"""Training MSE is the Keras training log (y/100), not an evaluation MAE."""
from train import O,D,np
import csv
data=np.array([np.load(O/f'coarseLig_recipe_{i}_cv{u}.npz')['curve'][:50] for i in range(1,6) for u in range(4)])
assert data.shape==(20,50,3)
rows=[]
for j in range(50):
 a=data[:,j];s=data[:,3]
 rows.append(dict(epoch=j+1,n=20,mean_logged_train_mse=float(a[:,1].mean()),mean_validation_mae_unweighted=float(a[:,0].mean()),mean_val_prediction_sd=float(a[:,2].mean()),both_lower_train_mse_and_higher_val_mae_than_epoch4=int(((a[:,1]<s[:,1])&(a[:,0]>s[:,0])).sum())))
with (D/'overfit_check.csv').open('w',encoding='utf-8',newline='') as z:
 w=csv.DictWriter(z,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print(rows[29])
