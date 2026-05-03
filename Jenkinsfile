pipeline {
    agent any

    stages {
        stage('Download and Preprocess') {
            steps {
                sh '''
                python3 -m venv ./my_env
                . ./my_env/bin/activate

                python3 -m ensurepip --upgrade
                pip install --upgrade pip setuptools
                pip install -r requirements.txt

                python3 download.py
                '''
            }
        }

        stage('Train Model') {
            steps {
                sh '''
                . ./my_env/bin/activate

                python3 train_model.py
                cat best_model.txt
                '''
            }
        }

        stage('Deploy Model') {
            steps {
                sh '''
                . ./my_env/bin/activate

                export BUILD_ID=dontKillMe
                export JENKINS_NODE_COOKIE=dontKillMe

                path_model=$(cat best_model.txt)

                mlflow models serve -m "$path_model" -p 5003 --no-conda &
                sleep 20
                '''
            }
        }

        stage('Healthy Check') {
            steps {
                sh '''
                curl -X POST http://127.0.0.1:5003/invocations \
                -H "Content-Type: application/json" \
                --data '{"inputs": [[19, 27.9, 0, 1, 1, 0, 0, 1]]}'
                '''
            }
        }
    }
}

