#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
import pingouin as pg
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from matplotlib.lines import Line2D
import matplotlib.lines as mlines
import math
import seaborn as sns


# # Antipredatory test

# In[25]:


df_at = pd.read_excel('/Users/jialexu/Desktop/Project4SelectiveBreeding/experiment/AntipredatorTest/data/AntipredatorTest_summary.xlsx',
                     sheet_name=0, index_col=0)
df_at = df_at.iloc[:, 1:]


# In[27]:


def exoutliers(series):
    mean=series.mean()
    std=series.std()
    limit1=mean-1.95*std
    limit2=mean+1.95*std
    return series.loc[(series>limit1)&(series<limit2)]


# In[29]:


####################################################
## statistical test between cohorts for each VC ##
####################################################
df_sda = df_at.loc[df_at['Category']=='SDA']
df_vda = df_at.loc[df_at['Category']=='VDA']
result_list = []
mean_list=[]
sem_list=[]
for vc in ['CT', 'VC1', 'VC2']:
    SDA_Z1 = df_sda.loc[df_sda['Visual_cue']==vc]['zone1_adjusted_duration']
    SDA_Z1_pro = exoutliers(SDA_Z1)
    mean_list.append(SDA_Z1_pro.mean())
    sem_list.append(SDA_Z1_pro.sem())
    
    VDA_Z1 = df_vda.loc[df_vda['Visual_cue']==vc]['zone1_adjusted_duration']
    VDA_Z1_pro = exoutliers(VDA_Z1)
    mean_list.append(VDA_Z1_pro.mean())
    sem_list.append(VDA_Z1_pro.sem())
    
    result_list.append(pg.ttest(x = SDA_Z1_pro, y=VDA_Z1_pro))
df_result = pd.concat(result_list)
df_result.index = ['CT', 'VC1', 'VC2']
df_result


# In[31]:


df = pd.concat((df_sda,df_vda))
df= df.sort_values(by='Visual_cue')
df = df.loc[df['Visual_cue'].isin(['CT', 'VC1', 'VC2'])]
f, ax = plt.subplots(1,1,figsize=(6,8))
color = {'SDA':'#DE8CBB', 'VDA':'#B0DAEF'}
sns.barplot(x = "Visual_cue",y = "zone1_adjusted_duration", hue = "Category",data = df, palette=color,ax=ax, capsize=0.2)

sns.stripplot(x="Visual_cue", y="zone1_adjusted_duration",hue = "Category",
              data=df, jitter=True,dodge=True, marker='o', color='black', 
              edgecolor='black',ax=ax, size=3,linewidth=1)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.axhline(120, linestyle= '-.', color = '#D9D9D9', linewidth= 5)
handles, labels = ax.get_legend_handles_labels()
ax.set_xticklabels(labels= ['no VC', 'VC1', 'VC2'], rotation=0, fontsize=25)
ax.set_yticks(np.arange(0,350,50))
ax.set_yticklabels(labels= np.arange(0,350, 50), rotation=0, fontsize=25)
ax.legend(handles[2:], labels[2:],loc = 'upper right', frameon=False, fontsize=25, ncol=2)
ax.set_xlabel("")
ax.set_ylabel("Zone 1 duration (s)",size=25)
ax.set_ylim(0,300)
plt.show()


# In[33]:


####################################################
## statistical test between VCs within each cohort ##
####################################################
ttest_list = []
mean_list = []
sem_list = []
for df in [df_sda, df_vda]:
    for vc in ['VC1', 'VC2']:
        x = df.loc[df['Visual_cue']==vc]['zone1_adjusted_duration']
        x_pro = exoutliers(x)
        y = df.loc[df['Visual_cue']=='CT']['zone1_adjusted_duration']
        y_pro = exoutliers(y)
        
        if y_pro.mean() in mean_list:
            
            mean_list.append(x_pro.mean())
            sem_list.append(x_pro.sem())
            
        else:
            mean_list.append(y_pro.mean())
            sem_list.append(y_pro.sem())
            mean_list.append(x_pro.mean())
            sem_list.append(x_pro.sem())
        
        ttest_list.append(pg.ttest(x = x_pro, y=y_pro))
        
df_ttest = pd.concat(ttest_list)
index1 = pd.MultiIndex.from_product([['SDA', 'VDA'],['VC1_vs_CT', 'VC2_vs_CT']])
df_ttest.index = index1
df_ttest


# In[ ]:




