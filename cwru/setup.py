""" The version suitable for Python3 developed based on https://github.com/Litchiware/cwru 
    modifies some codes so that it can run normally under Python3."""

from setuptools import setup


def readme():
    with open('README.md') as f:
        return f.read()

setup(name='cwru',
      version='0.3',
      description='Case Western Reserve University Bearing Data(For Python3)',
      long_description=readme(),
      long_description_content_type="text/markdown",
      classifiers=[
          'Development Status :: 3 - Alpha',
          'License :: OSI Approved :: MIT License',
          'Programming Language :: Python :: 3.x',
          'Topic :: Scientific/Engineering :: Information Analysis',
      ],
      keywords='cwru bearing fault diagnosis dataset',
      url='https://github.com/Litchiware/cwru',
      author='Liangmin Li',
      author_email='1508490934@qq.com',
      license='MIT',
      packages=['cwru'],
      install_requires=[
          'numpy',
          'scipy',
      ],
      include_package_data=True,
      test_suite='tests',
      zip_safe=False)
